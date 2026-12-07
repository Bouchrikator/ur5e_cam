#include <cstdio>
#include <rclcpp/rclcpp.hpp>
#include "eyeinhand_calibration.hpp"
#include "calibration_solver_interface/srv/eye_in_hand_calibration_srv.hpp"

using namespace std;


void solve_calibration(const std::shared_ptr<calibration_solver_interface::srv::EyeInHandCalibrationSRV::Request> request,
          std::shared_ptr<calibration_solver_interface::srv::EyeInHandCalibrationSRV::Response>response)
{


    // =================================================================
    // ================  Recover and reformat input data ===============
    // =================================================================


    // Read measured input data
    vector<Eigen::Vector4d> TJs;  // ICP translations as pure imaginary quaternion (0;x;y;z)
    vector<Eigen::Vector4d> TIs;  // TF translations as pure imaginary quaternion (0;x;y;z)
    vector<Eigen::Vector4d> QIs;  // TF rotations as quaternion

    const auto& tjs_arr = request->tjs.data; // Access the underlying data
    const auto& tis_arr = request->tis.data; // Access the underlying data
    const auto& qis_arr = request->qis.data; // Access the underlying data


    //  ====== Check the TJs, TIs and QIs are in the proper format ======
    // Check if the size of TJs is a multiple of 3
    if (tjs_arr.size() % 3 != 0) {
        throw std::runtime_error("The size of tjs data is not a multiple of 3.");
    }

    // Check if the size of TIs is a multiple of 3
    if (tis_arr.size() % 3 != 0) {
        throw std::runtime_error("The size of tis data is not a multiple of 3.");
    }

    // Check if the size of QIs is a multiple of 4
    if (qis_arr.size() % 4 != 0) {
        throw std::runtime_error("The size of qis data is not a multiple of 4.");
    }

    if (tjs_arr.size()/3<11 || tis_arr.size()/3<11 || qis_arr.size()/4<11){
        RCLCPP_ERROR(rclcpp::get_logger("rclcpp"), "Require at least 11 positions recorded");
        return;
    }


    //  ====== Reformat the TJs, TIs and QIs vectors in the proper way ======
    for (size_t i = 0; i < tjs_arr.size(); i += 3) {
        Eigen::Vector4d vec;
        vec << 0, tjs_arr[i], tjs_arr[i + 1], tjs_arr[i + 2];
        TJs.push_back(vec);
    }


    for (size_t i = 0; i < tis_arr.size(); i += 3) {
        Eigen::Vector4d vec;
        vec << 0, tis_arr[i], tis_arr[i + 1], tis_arr[i + 2];
        TIs.push_back(vec);
    }

    for (size_t i = 0; i < qis_arr.size(); i += 4) {
        Eigen::Vector4d vec;
        vec << qis_arr[i], qis_arr[i + 1], qis_arr[i + 2], qis_arr[i + 3];
        QIs.push_back(vec);
    }

    RCLCPP_INFO(rclcpp::get_logger("rclcpp"), "New solving request recieved with correctly sized TJs,TIs and QIs.");



    // =================================================================
    // ===================  Build the solving problem ==================
    // =================================================================

    // Read initialization parameters
    Eigen::Vector4d Qx0 (request->qx0[0], request->qx0[1], request->qx0[2], request->qx0[3]) ;
    Eigen::Vector3d Tx0 (request->tx0[0], request->tx0[1], request->tx0[2]);
    Eigen::Vector3d Tb0 (request->tb0[0], request->tb0[1], request->tb0[2]);

    RCLCPP_INFO(rclcpp::get_logger("rclcpp"), "\nInitial parameters:\nQx0: [%f, %f, %f, %f]\nTx0: [%f, %f, %f]\nTb0: [%f, %f, %f]",
        Qx0(0), Qx0(1), Qx0(2), Qx0(3),
        Tx0(0), Tx0(1), Tx0(2),
        Tb0(0), Tb0(1), Tb0(2));
    

    // Create the calibration solver
    EyeInHandCalibration calibrator(TJs, TIs, QIs);
    

    // Run the calibration process
    RCLCPP_INFO(rclcpp::get_logger("rclcpp"), "Initialize the calibrator.");
    calibrator.initialize(Qx0, Tx0, Tb0);




    // =================================================================
    // ========================= Run Solver ============================
    // =================================================================


    RCLCPP_INFO(rclcpp::get_logger("rclcpp"), "Run the optimization.");
    calibrator.setupOptimizationProblem();
    bool result = calibrator.solveOptimizationProblem();




    // =================================================================
    // =========================   Results  ============================
    // =================================================================

    if (result) {
        response->qx = calibrator.returnQx();
        response->tx = calibrator.returnTx();
        response->tb = calibrator.returnTb();

        RCLCPP_INFO(rclcpp::get_logger("rclcpp"), 
                "sending back response: \nQx: [%f, %f, %f, %f]\nTx: [%f, %f, %f]\nTb: [%f, %f, %f]",
                response->qx[0], response->qx[1], response->qx[2], response->qx[3],
                response->tx[0], response->tx[1], response->tx[2],
                response->tb[0], response->tb[1], response->tb[2]);
    }
    else {
        RCLCPP_ERROR(rclcpp::get_logger("rclcpp"), "Failed to solve the calibration problem.");
        response->qx.fill(0);
        response->tx.fill(0);
        response->tb.fill(0);
    }
}

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    std::shared_ptr<rclcpp::Node> node = rclcpp::Node::make_shared("claibration_solver_server");
    rclcpp::Service<calibration_solver_interface::srv::EyeInHandCalibrationSRV>::SharedPtr service = node->create_service<calibration_solver_interface::srv::EyeInHandCalibrationSRV>("SolveCalibration", &solve_calibration);
    RCLCPP_INFO(rclcpp::get_logger("rclcpp"), "Ready to solve calibration");

    rclcpp::spin(node);
    rclcpp::shutdown();
}