/* ----------------------------------------------------------------------------

 * GTSAM Copyright 2010, Georgia Tech Research Corporation,
 * Atlanta, Georgia 30332-0415
 * All Rights Reserved
 * Authors: Frank Dellaert, et al. (see THANKS for the full author list)

 * See LICENSE for the license information

 * -------------------------------------------------------------------------- */

// testGnssMeasurementFactor.cpp
// Test custom GNSS batches using only the shared measurement header.
// Authors: GTSAM contributors

#include <CppUnitLite/TestHarness.h>
#include <gtsam/base/Testable.h>
#include <gtsam/gnss/CarrierPhaseFactor.h>
#include <gtsam/gnss/GnssMeasurementFactor.h>
#include <gtsam/gnss/PseudorangeFactor.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/factorTesting.h>
#include <gtsam/slam/BetweenFactor.h>

#include <array>
#include <cmath>
#include <vector>

#include "gnssTestHelpers.h"

using namespace gtsam;

// Keep DopplerFactor.h out of this translation unit. A custom batch must
// transform local velocities even when no concrete Doppler factor is visible.
TEST(GnssMeasurementFactor, LocalVelocity) {
  using Batch = gnss::VelocityMeasurementFactor<
      gnss::RangeRate, std::tuple<>,
      gnss::RangePolicy<gnss::RangeRate, 0, true>, gnss::ReferenceDifferences>;
  struct CustomDoppler : Batch {
    explicit CustomDoppler(const Pose3& frame) : Batch({1}, frame, nullptr) {}
  };

  const Rot3 rotation = Rot3::Rz(M_PI_2);
  CustomDoppler factor(Pose3(rotation, Point3::Zero()));
  gnss::RangeRate reference, target;
  reference.velocityGradient = Vector3::UnitX();
  target.velocityGradient = Vector3::UnitZ();
  factor.add(reference, 0.0);
  factor.add(target, 0.0);

  const Matrix3 Q = rotation.matrix();
  const auto& epoch = factor.epoch();
  EXPECT(reference.equals(epoch.model(0)));
  EXPECT(target.equals(epoch.model(1)));

  const Vector3 velocity = Vector3::UnitY();
  Values values;
  values.insert(1, velocity);
  const Vector3 difference =
      reference.velocityGradient - target.velocityGradient;
  const double expected = difference.dot(Q * velocity);
  const Matrix13 expectedH = difference.transpose() * Q;
  std::vector<Matrix> H;
  EXPECT_DOUBLES_EQUAL(-1.0, expected, 1e-12);
  EXPECT_DOUBLES_EQUAL(expected, factor.unwhitenedError(values)(0), 1e-12);
  EXPECT_DOUBLES_EQUAL(expected, factor.unwhitenedError(values, H)(0), 1e-12);
  EXPECT(assert_equal(Matrix(expectedH), H.at(0)));
}

// A translated frame changes position but leaves velocity unchanged, even
// when both factors use the same keys, observations and prediction policy.
TEST(GnssMeasurementFactor, PositionAndVelocityAreDistinct) {
  using Policy = gnss::RangePolicy<gnss::RangeRate, 0, true>;
  struct Position
      : gnss::PositionMeasurementFactor<gnss::RangeRate, std::tuple<>, Policy> {
    explicit Position(const Pose3& frame)
        : PositionMeasurementFactor({1}, frame, nullptr) {}
  };
  struct Velocity
      : gnss::VelocityMeasurementFactor<gnss::RangeRate, std::tuple<>, Policy> {
    explicit Velocity(const Pose3& frame)
        : VelocityMeasurementFactor({1}, frame, nullptr) {}
  };

  const Pose3 frame(Rot3(), Point3(10, 0, 0));
  Position position(frame);
  Velocity velocity(frame);
  gnss::RangeRate xCoordinate;
  xCoordinate.velocityGradient = Vector3::UnitX();
  position.add(xCoordinate, 0.0);
  velocity.add(xCoordinate, 0.0);

  Values values;
  values.insert(1, Vector3(1, 0, 0));
  EXPECT_DOUBLES_EQUAL(11.0, position.unwhitenedError(values)(0), 1e-12);
  EXPECT_DOUBLES_EQUAL(1.0, velocity.unwhitenedError(values)(0), 1e-12);
  EXPECT(!position.equals(velocity));
  EXPECT(!velocity.equals(position));
}

/* ************************************************************************* */
// Estimate the antenna lever arm with every factor that takes a body pose.
namespace leverArm {

using symbol_shorthand::A;  // ambiguity [cycles]
using symbol_shorthand::C;  // receiver clock bias [s]
using symbol_shorthand::D;  // satellite correction or ionosphere [m]
using symbol_shorthand::L;  // lever arm in the body frame [m]
using symbol_shorthand::X;  // body pose
using symbol_shorthand::Z;  // zenith wet delay [m]

const Point3 kArm(0.8, -0.35, 1.6);
const Point3& kBase = gnss_test::dd::kBasePos;

// Satellites spread over the sky above the base, as seen in local ENU axes.
std::vector<Point3> satellites(const Pose3& ecef_T_nav) {
  std::vector<Point3> result;
  for (const auto& [azimuth, elevation] :
       std::array<std::pair<double, double>, 6>{{{0.3, 1.2},
                                                 {1.4, 0.5},
                                                 {2.5, 0.8},
                                                 {3.6, 0.4},
                                                 {4.4, 0.9},
                                                 {5.6, 0.6}}}) {
    const Point3 direction(std::cos(elevation) * std::sin(azimuth),
                           std::cos(elevation) * std::cos(azimuth),
                           std::sin(elevation));
    result.push_back(ecef_T_nav.transformFrom(Point3(2.2e7 * direction)));
  }
  return result;
}

// One value for each kind of variable, away from zero so that no term cancels.
Values makeValues(const Pose3& pose, const Point3& arm) {
  Values values;
  values.insert(X(0), pose);
  values.insert(L(0), arm);
  values.insert(C(0), 3e-8);
  values.insert(Z(0), 0.2);
  for (size_t i = 0; i < 6; ++i) {
    values.insert(A(i), 5.0 - 2.0 * i);
    values.insert(D(i), 1.5 + 0.5 * i);
  }
  return values;
}

// Visit all twelve pose factors. Each call supplies an empty batch built with
// a fixed arm, the matching batch that estimates it, and a function that adds
// the same six observations to either one.
template <class Check>
void forEachFactor(const std::optional<Pose3>& frame, const Pose3& skyFrame,
                   const Check& check) {
  const gnss::LeverArm fixed(kArm);
  const auto sats = satellites(skyFrame);
  const double wavelength = gnss_test::kLambdaL1;

  // Call the constructor with or without a navigation frame.
  const auto visit = [&](auto type, const auto& addRow, auto... keys) {
    using Factor = decltype(type);
    const auto fill = [&](Factor& factor) {
      for (size_t i = 0; i < sats.size(); ++i)
        addRow(factor, i, sats[i], 3.0 + i, 0.5 + 0.1 * i);
    };
    if (frame) {
      check(Factor(keys..., fixed, *frame), Factor(keys..., L(0), *frame),
            fill);
    } else {
      check(Factor(keys..., fixed), Factor(keys..., L(0)), fill);
    }
  };

  // Standalone observations of one receiver.
  const auto code = [](auto& f, size_t, const Point3& s, double z, double w) {
    f.add(gnss::Pseudorange(s), z, w);
  };
  const auto phase = [&](auto& f, size_t i, const Point3& s, double z,
                         double w) {
    f.add(A(i), gnss::CarrierPhase(wavelength, s), z, w);
  };
  visit(PseudorangeFactorArm(), code, X(0), C(0));
  visit(CarrierPhaseFactorArm(), phase, X(0), C(0));

  // Atmospheric delays add a second shared scalar and a per-satellite key.
  const auto pppCode = [](auto& f, size_t i, const Point3& s, double z,
                          double w) {
    f.add(D(i), gnss::AtmosphericPseudorange(gnss::Pseudorange(s), 1.3, 1.6), z,
          w);
  };
  const auto pppPhase = [&](auto& f, size_t i, const Point3& s, double z,
                            double w) {
    f.add(D(i), A(i),
          gnss::AtmosphericCarrierPhase(gnss::CarrierPhase(wavelength, s), 1.3,
                                        1.6),
          z, w);
  };
  visit(UndifferencedPseudorangeFactorArm(), pppCode, X(0), C(0), Z(0));
  visit(UndifferencedCarrierPhaseFactorArm(), pppPhase, X(0), C(0), Z(0));

  // Raw observations with an estimated correction for each satellite.
  const auto correctedCode = [](auto& f, size_t i, const Point3& s, double z,
                                double w) {
    f.add(D(i), gnss::Pseudorange(s), z, w);
  };
  const auto correctedPhase = [&](auto& f, size_t i, const Point3& s, double z,
                                  double w) {
    f.add(D(i), A(i), gnss::CarrierPhase(wavelength, s), z, w);
  };
  visit(DifferentialPseudorangeFactorArm(), correctedCode, X(0), C(0));
  visit(DifferentialCarrierPhaseFactorArm(), correctedPhase, X(0), C(0));
  visit(SatelliteDifferencePseudorangeFactorArm(), correctedCode, X(0));
  visit(SatelliteDifferenceCarrierPhaseFactorArm(), correctedPhase, X(0));

  // Rover-minus-base observations against a surveyed base.
  const auto baseCode = [](auto& f, size_t, const Point3& s, double z,
                           double w) {
    f.add(gnss::DifferencedPseudorange(kBase, s, s), z, w);
  };
  const auto basePhase = [&](auto& f, size_t i, const Point3& s, double z,
                             double w) {
    f.add(A(i), gnss::DifferencedCarrierPhase(wavelength, kBase, s, s), z, w);
  };
  visit(ReceiverDifferencePseudorangeFactorArm(), baseCode, X(0), C(0));
  visit(ReceiverDifferenceCarrierPhaseFactorArm(), basePhase, X(0), C(0));
  visit(DoubleDifferencePseudorangeFactorArm(), baseCode, X(0));
  visit(DoubleDifferenceCarrierPhaseFactorArm(), basePhase, X(0));
}

// Local navigation frame at the base, with a body pose in each frame.
const Pose3 kEcefTnav(gnss_test::tokyo::ecefTnav().rotation(), kBase);
const Pose3 kNavPose(Rot3::Ypr(0.7, 0.1, -0.2), Point3(30, -12, 4));

// At the true offset, the estimated arm must reproduce the fixed-arm factor:
// the same errors, and the same Jacobian for every variable they share.
TEST(GnssMeasurementFactor, EstimatedArmMatchesFixedArm) {
  size_t count = 0;
  const auto check = [&](const Pose3& pose) {
    return [&, pose](auto fixed, auto estimated, const auto& fill) {
      fill(fixed);
      fill(estimated);
      const Values values = makeValues(pose, kArm);
      std::vector<Matrix> H, G;
      EXPECT(assert_equal(fixed.unwhitenedError(values, H),
                          estimated.unwhitenedError(values, G), 1e-9));
      CHECK(G.size() == H.size() + 1);
      for (size_t j = 0; j < fixed.keys().size(); ++j) {
        const size_t k = std::find(estimated.keys().begin(),
                                   estimated.keys().end(), fixed.keys()[j]) -
                         estimated.keys().begin();
        CHECK(k < G.size());
        EXPECT(assert_equal(H[j], G[k], 1e-9));
      }
      EXPECT_DOUBLES_EQUAL(fixed.error(values), estimated.error(values), 1e-6);
      ++count;
    };
  };
  forEachFactor(kEcefTnav, kEcefTnav, check(kNavPose));
  forEachFactor({}, kEcefTnav, check(kEcefTnav * kNavPose));
  EXPECT_LONGS_EQUAL(24, count);
}

// Compare the pose and lever arm Jacobians with finite differences away from
// the solution, for body poses in a local frame and in ECEF. Also check that
// linearize() weights the rows like the generic path.
TEST(GnssMeasurementFactor, EstimatedArmJacobians) {
  size_t count = 0;
  const auto check = [&](const Pose3& pose) {
    return [&, pose](auto, auto factor, const auto& fill) {
      fill(factor);
      const Values values = makeValues(pose, Point3(0.3, 0.2, 1.1));
      // The clock enters in seconds, so its derivative is the speed of light.
      // Compare the arm and pose on their own scale instead of a common step.
      std::vector<Matrix> H;
      factor.unwhitenedError(values, H);
      for (const Key key : {X(0), L(0)}) {
        const size_t j =
            std::find(factor.keys().begin(), factor.keys().end(), key) -
            factor.keys().begin();
        const double step = 1e-2;
        Matrix numerical(H[j].rows(), H[j].cols());
        for (Eigen::Index c = 0; c < H[j].cols(); ++c) {
          VectorValues delta;
          delta.insert(key, Vector::Unit(H[j].cols(), c) * step);
          const Vector plus = factor.unwhitenedError(values.retract(delta));
          const Vector minus =
              factor.unwhitenedError(values.retract(-1 * delta));
          numerical.col(c) = (plus - minus) / (2 * step);
        }
        EXPECT(assert_equal(numerical, H[j], 1e-4));
      }
      EXPECT(assert_equal(
          factor.NoiseModelFactor::linearize(values)->augmentedJacobian(),
          factor.linearize(values)->augmentedJacobian(), 1e-9));
      ++count;
    };
  };
  forEachFactor(kEcefTnav, kEcefTnav, check(kNavPose));
  forEachFactor({}, kEcefTnav, check(kEcefTnav * kNavPose));
  EXPECT_LONGS_EQUAL(24, count);
}

// The lever arm follows the shared keys and precedes the observation keys, so
// that adding observations never moves it.
TEST(GnssMeasurementFactor, EstimatedArmKeys) {
  CarrierPhaseFactorArm factor(X(0), C(0), L(0));
  EXPECT((KeyVector{X(0), C(0), L(0)} == factor.keys()));
  const gnss::CarrierPhase model(gnss_test::kLambdaL1,
                                 gnss_test::sample::kSatPos);
  factor.add(A(3), model, 1.0);
  factor.add(A(1), model, 2.0);
  EXPECT((KeyVector{X(0), C(0), L(0), A(3), A(1)} == factor.keys()));
  EXPECT((KeyVector{A(3)} == factor.observationKeys(0)));
  EXPECT((KeyVector{A(1)} == factor.observationKeys(1)));

  CHECK(factor.leverArmKey().has_value());
  EXPECT_LONGS_EQUAL(L(0), *factor.leverArmKey());
  EXPECT(!CarrierPhaseFactorArm(X(0), C(0), gnss::LeverArm(kArm))
              .leverArmKey()
              .has_value());

  // A keyed factor has no fixed offset to return.
  CHECK_EXCEPTION(factor.arm(), std::logic_error);

  // One key cannot stand for two different variables.
  CHECK_EXCEPTION(CarrierPhaseFactorArm(X(0), C(0), X(0)),
                  std::invalid_argument);
  CHECK_EXCEPTION(factor.add(L(0), model, 1.0), std::invalid_argument);
}

// Clones keep the lever arm key. Factors with the same keys differ when one of
// them reads its third key as an ambiguity.
TEST(GnssMeasurementFactor, EstimatedArmCloneAndEquals) {
  forEachFactor(kEcefTnav, kEcefTnav,
                [&](auto fixed, auto estimated, const auto& fill) {
                  fill(fixed);
                  fill(estimated);
                  EXPECT(estimated.equals(*estimated.clone()));
                  EXPECT(!estimated.equals(fixed));
                  EXPECT(!fixed.equals(estimated));
                });
}

// A batch without residuals keeps its keys and the width of the lever arm.
TEST(GnssMeasurementFactor, EstimatedArmEmptyBatch) {
  const Values values = makeValues(kNavPose, kArm);
  const DoubleDifferencePseudorangeFactorArm factor(X(0), L(0), kEcefTnav);
  const auto linear = factor.linearize(values);
  EXPECT((KeyVector{X(0), L(0)} == linear->keys()));
  EXPECT_LONGS_EQUAL(6, linear->getDim(linear->find(X(0))));
  EXPECT_LONGS_EQUAL(3, linear->getDim(linear->find(L(0))));
}

// A double difference with only its reference satellite has no residuals yet.
// Its empty Jacobian blocks must still have the width of each variable.
TEST(GnssMeasurementFactor, EstimatedArmReferenceOnly) {
  const Values values = makeValues(kNavPose, kArm);
  const Point3 satellite = satellites(kEcefTnav).front();
  DoubleDifferenceCarrierPhaseFactorArm factor(X(0), L(0), kEcefTnav);
  factor.add(A(0),
             gnss::DifferencedCarrierPhase(gnss_test::kLambdaL1, kBase,
                                           satellite, satellite),
             1.0);
  EXPECT((KeyVector{X(0), L(0), A(0)} == factor.keys()));

  std::vector<Matrix> H;
  EXPECT_LONGS_EQUAL(0, factor.unwhitenedError(values, H).size());
  CHECK(H.size() == 3);
  EXPECT(assert_equal(Matrix(Matrix::Zero(0, 6)), H[0]));
  EXPECT(assert_equal(Matrix(Matrix::Zero(0, 3)), H[1]));
  EXPECT(assert_equal(Matrix(Matrix::Zero(0, 1)), H[2]));

  const auto linear = factor.linearize(values);
  EXPECT((factor.keys() == linear->keys()));
  EXPECT_LONGS_EQUAL(3, linear->getDim(linear->find(L(0))));
}

// Drive with accurate relative motion, such as an inertial navigation system
// provides, and noise-free double differences. Both the body poses and the
// lever arm start from a wrong value.
NonlinearFactorGraph driveGraph(const std::vector<Pose3>& poses,
                                Values* initial) {
  const auto sats = satellites(kEcefTnav);
  const auto attitude = noiseModel::Diagonal::Sigmas(
      (Vector6() << Vector3::Constant(1e-3), Vector3::Constant(100))
          .finished());
  const auto odometry = noiseModel::Diagonal::Sigmas(
      (Vector6() << Vector3::Constant(1e-4), Vector3::Constant(1e-2))
          .finished());
  const Pose3 offset(Rot3::Ypr(0.02, -0.01, 0.01), Point3(0.5, -0.4, 0.3));

  NonlinearFactorGraph graph;
  graph.addPrior(X(0), poses[0], attitude);
  for (size_t k = 0; k < poses.size(); ++k) {
    DoubleDifferencePseudorangeFactorArm factor(X(k), L(0), kEcefTnav);
    const Point3 antenna =
        kEcefTnav.transformFrom(poses[k].transformFrom(kArm));
    for (const Point3& satellite : sats) {
      const gnss::DifferencedPseudorange model(kBase, satellite, satellite);
      factor.add(model, model(antenna), 0.01);
    }
    graph.push_back(factor);
    if (k > 0) {
      graph.emplace_shared<BetweenFactor<Pose3>>(
          X(k - 1), X(k), poses[k - 1].between(poses[k]), odometry);
    }
    initial->insert(X(k), poses[k] * offset);
  }
  initial->insert(L(0), Point3(0, 0, 0));
  return graph;
}

// Turning and pitching separate the antenna from the body origin.
TEST(GnssMeasurementFactor, RecoversArmFromRotation) {
  std::vector<Pose3> poses{Pose3()};
  for (int k = 1; k < 20; ++k) {
    poses.push_back(poses.back() * Pose3(Rot3::Ypr(0.2, 0.1 * std::sin(k), 0),
                                         Point3(2, 0, 0)));
  }
  Values initial;
  const NonlinearFactorGraph graph = driveGraph(poses, &initial);
  const Values result = LevenbergMarquardtOptimizer(graph, initial).optimize();
  EXPECT(assert_equal(kArm, result.at<Point3>(L(0)), 1e-3));
  EXPECT(assert_equal(poses.back(), result.at<Pose3>(X(19)), 1e-3));
}

// On a straight line, shifting the body origin and the lever arm in opposite
// directions leaves every GNSS and odometry residual unchanged. The position
// prior is too weak to choose between them.
TEST(GnssMeasurementFactor, StraightDriveCannotSeeArm) {
  std::vector<Pose3> poses;
  for (int k = 0; k < 20; ++k)
    poses.emplace_back(Rot3(), Point3(2.0 * k, 0, 0));
  Values initial;
  const NonlinearFactorGraph graph = driveGraph(poses, &initial);

  const Vector3 shift(0.4, -0.7, 0.2);
  Values truth, shifted;
  truth.insert(L(0), kArm);
  shifted.insert(L(0), Point3(kArm + shift));
  for (size_t k = 0; k < poses.size(); ++k) {
    truth.insert(X(k), poses[k]);
    shifted.insert(X(k), Pose3(Rot3(), poses[k].translation() - shift));
  }
  EXPECT_DOUBLES_EQUAL(0.0, graph.error(truth), 1e-6);
  EXPECT_DOUBLES_EQUAL(0.0, graph.error(shifted), 1e-3);
}

}  // namespace leverArm

/* ************************************************************************* */
int main() {
  TestResult tr;
  return TestRegistry::runAllTests(tr);
}
/* ************************************************************************* */
