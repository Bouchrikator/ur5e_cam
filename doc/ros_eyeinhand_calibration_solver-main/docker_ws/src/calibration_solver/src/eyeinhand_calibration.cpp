#include <numeric>
#include <vector>
#include "common_include.h"
#include "eyeinhand_calibration.hpp"


// =================================================================
// ===========  Sub functions to build the cost function ===========
// =================================================================

double sigma1(const Eigen::Vector4d& qi) {
    return qi(0) * qi(0) - qi(1) * qi(1) - qi(2) * qi(2) + qi(3) * qi(3);
}

double sigma2(const Eigen::Vector4d& qi) {
    return qi(0) * qi(0) - qi(1) * qi(1) + qi(2) * qi(2) - qi(3) * qi(3);
}

double sigma3(const Eigen::Vector4d& qi) {
    return qi(0) * qi(0) + qi(1) * qi(1) - qi(2) * qi(2) - qi(3) * qi(3);
}

double sigma4(const Eigen::Vector4d& qi) {
    return 2 * qi(0) * qi(3) - 2 * qi(1) * qi(2);
}

double sigma5(const Eigen::Vector4d& qi) {
    return 2 * qi(0) * qi(2) - 2 * qi(1) * qi(3);
}

double sigma6(const Eigen::Vector4d& qi) {
    return 2 * qi(0) * qi(1) - 2 * qi(2) * qi(3);
}

double sigma7(const Eigen::Vector4d& qi) {
    return 2 * qi(0) * qi(3) + 2 * qi(1) * qi(2);
}

double sigma8(const Eigen::Vector4d& qi) {
    return 2 * qi(0) * qi(2) + 2 * qi(1) * qi(3);
}

double sigma9(const Eigen::Vector4d& qi) {
    return 2 * qi(0) * qi(1) + 2 * qi(2) * qi(3);
}

//#########################################################################################




// =================================================================
// ================  Setup of the solving problem ==================
// =================================================================


// --- Initialization of the data structure ---
void EyeInHandCalibration::initialize(
    const Eigen::Vector4d& Qx = Eigen::Vector4d(0.0, 1.0, 1.0, 1.0), 
    const Eigen::Vector3d& Tx = Eigen::Vector3d(0.0, 0.0, 0.0), 
    const Eigen::Vector3d& Tb = Eigen::Vector3d(0.0, 0.0, 0.0)) {

    // initialize Rx as quaternion
    x[0] = Qx[0]; 
    x[1] = Qx[1]; 
    x[2] = Qx[2];
    x[3] = Qx[3];
    // initialize Tx
    x[4] = Tx[0];
    x[5] = Tx[1];
    x[6] = Tx[2];
    // Initialize tb
    x[7] = Tb[0];
    x[8] = Tb[1]; 
    x[9] = Tb[2]; 
}

// --- Building the cost function ---
void EyeInHandCalibration::setupOptimizationProblem() {
    for (auto i = 0; i < TJs.size(); i++) {
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<f1, 1, 10>(new f1(TIs[i], TJs[i], QIs[i])),
            nullptr,
            x
        );

        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<f2, 1, 10>(new f2(TIs[i], TJs[i], QIs[i])),
            nullptr,
            x
        );

        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<f3, 1, 10>(new f3(TIs[i], TJs[i], QIs[i])),
            nullptr,
            x
        );

        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<f4, 1, 10>(new f4(TIs[i], TJs[i], QIs[i])),
            nullptr,
            x
        );
    }
    problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<PENALTY, 1, 10>(new PENALTY()),
        nullptr,
        x
    );
}

// =================================================================
// ========================= Run Solver ============================
// =================================================================


// --- Solving the optimization problem ---
bool EyeInHandCalibration::solveOptimizationProblem() {
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR;
    options.minimizer_type = ceres::TRUST_REGION;
    options.max_num_iterations = 10000;
    options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
    options.num_threads = 3;
    options.minimizer_progress_to_stdout = true;

    ceres::Solver::Summary summary;
    chrono::steady_clock::time_point t1 = chrono::steady_clock::now();

    ceres::Solve(options, &problem, &summary);

    chrono::steady_clock::time_point t2 = chrono::steady_clock::now();
    chrono::duration<double> time_used = chrono::duration_cast<chrono::duration<double>>(t2 - t1);
    cout << "Solve time cost = " << time_used.count() << " seconds." << endl;
    cout << summary.BriefReport() << endl;
    if (summary.termination_type == ceres::CONVERGENCE) {
        return true;
    } else {
        return false;
    }
}


// --- Displaying the results ---
void EyeInHandCalibration::displayResults() {
    Eigen::Quaterniond Qx(x[0], x[1], x[2], x[3]);
    Eigen::Vector3d Tx(x[4], x[5], x[6]);
    Eigen::Vector3d Tb(x[7], x[8], x[9]);

    cout << "Estimated Qx: " << Qx.x() << " " << Qx.y() << " " << Qx.z() << " " << Qx.w() << endl;
    cout << "Estimated Tx: " << Tx.transpose() << endl;
    cout << "Estimated Tb: " << Tb.transpose() << endl;
}

// =================================================================
// ====   Return functions to recover results from the solver  =====
// =================================================================


// --- Qx ----
std::array<double, 4> EyeInHandCalibration::returnQx(){
    std::array<double, 4> Qx = {x[0], x[1], x[2], x[3]};
    return Qx;
}

// --- Tx ----
std::array<double, 3> EyeInHandCalibration::returnTx(){
    std::array<double, 3> Tx = {x[4], x[5], x[6]};
    return Tx;
}

// --- Tb ----
std::array<double, 3> EyeInHandCalibration::returnTb(){
    std::array<double, 3> Tb = {x[7], x[8], x[9]};
    return Tb;
}