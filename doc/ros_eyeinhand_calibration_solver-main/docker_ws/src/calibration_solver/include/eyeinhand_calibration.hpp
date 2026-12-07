#ifndef EyeInHandCalibration_H
#define EyeInHandCalibration_H

#include <Eigen/Dense>
#include <ceres/ceres.h>
#include <vector>


using namespace std;

// Constants
const int lamda = 1000000;
const double RANSACthreshold = 0.0005;

// Function declarations
double sigma1(const Eigen::Vector4d& qi);
double sigma2(const Eigen::Vector4d& qi);
double sigma3(const Eigen::Vector4d& qi);
double sigma4(const Eigen::Vector4d& qi);
double sigma5(const Eigen::Vector4d& qi);
double sigma6(const Eigen::Vector4d& qi);
double sigma7(const Eigen::Vector4d& qi);
double sigma8(const Eigen::Vector4d& qi);
double sigma9(const Eigen::Vector4d& qi);

struct f1 {
    f1 (Eigen::Vector4d ti, Eigen::Vector4d tj, Eigen::Vector4d qi) :
        _ti(ti), _tj(tj), _qi(qi) {}

    template <typename T>
    bool operator() (const T* const x,   // arguments, 10 dimension
                     T* residual) const  // residual error
    {
        T qx[4] = {x[0], x[1], x[2], x[3]};
        T tx[4] = {T(0.0), x[4], x[5], x[6]};
        T tb[4] = {T(0.0), x[7], x[8], x[9]};

        residual[0] = T(
                    - qx[1] * (_ti[1] - _tj[1]) - qx[2] * (_ti[2] - _tj[2]) - qx[3] * (_ti[3] - _tj[3])
                - qx[1] * tx[1] - qx[2] * tx[2] - qx[3] * tx[3]
                - tb[1] * (qx[1] * sigma3(_qi) + qx[2] * sigma7(_qi) - qx[3] * sigma5(_qi))
                - tb[2] * (qx[2] * sigma2(_qi) - qx[1] * sigma4(_qi) + qx[3] * sigma9(_qi))
                - tb[3] * (qx[3] * sigma1(_qi) + qx[1] * sigma8(_qi) - qx[2] * sigma6(_qi))
                );

        return true;
    }

    const Eigen::Vector4d _ti, _tj, _qi;
};


struct f2 {
    f2 (Eigen::Vector4d ti, Eigen::Vector4d tj, Eigen::Vector4d qi) :
        _ti(ti), _tj(tj), _qi(qi) {}

    template <typename T>
    bool operator() (const T* const x,  // arguments, 10 dimension
                     T* residual) const // residual error
    {
        T qx[4] = {x[0], x[1], x[2], x[3]};
        T tx[4] = {T(0.0), x[4], x[5], x[6]};
        T tb[4] = {T(0.0), x[7], x[8], x[9]};

        residual[0] = T(
                    qx[0] * (_ti[1] - _tj[1]) + qx[0] * tx[1] - qx[2] * tx[3] + qx[3] * tx[2]
                - qx[3] * (_ti[2] + _tj[2]) + qx[2] * (_ti[3] + _tj[3])
                - tb[1] * (qx[2] * sigma5(_qi) - qx[0] * sigma3(_qi) + qx[3] * sigma7(_qi))
                - tb[2] * (qx[3] * sigma2(_qi) + qx[0] * sigma4(_qi) - qx[2] * sigma9(_qi))
                + tb[3] * (qx[2] * sigma1(_qi) + qx[0] * sigma8(_qi) + qx[3] * sigma6(_qi))
                );

        return true;
    }
    const Eigen::Vector4d _ti, _tj, _qi;
};


struct f3 {
    f3 (Eigen::Vector4d ti, Eigen::Vector4d tj, Eigen::Vector4d qi) :
        _ti(ti), _tj(tj), _qi(qi) {}

    template <typename T>
    bool operator() (const T* const x,  // arguments, 10 dimension
                     T* residual) const // residual error
    {
        T qx[4] = {x[0], x[1], x[2], x[3]};
        T tx[4] = {T(0.0), x[4], x[5], x[6]};
        T tb[4] = {T(0.0), x[7], x[8], x[9]};

        residual[0] = T(
                    qx[0] * (_ti[2] - _tj[2]) + qx[0] * tx[2] + qx[1] * tx[3] - qx[3] * tx[1]
                + qx[3] * (_ti[1] + _tj[1]) - qx[1] * (_ti[3] + _tj[3])
                + tb[1] * (qx[3] * sigma3(_qi) + qx[0] * sigma7(_qi) + qx[1] * sigma5(_qi))
                - tb[2] * (qx[1] * sigma9(_qi) - qx[0] * sigma2(_qi) + qx[3] * sigma4(_qi))
                - tb[3] * (qx[1] * sigma1(_qi) + qx[0] * sigma6(_qi) - qx[3] * sigma8(_qi))
                );

        return true;
    }
    const Eigen::Vector4d _ti, _tj, _qi;
};


struct f4 {
    f4 (Eigen::Vector4d ti, Eigen::Vector4d tj, Eigen::Vector4d qi) :
        _ti(ti), _tj(tj), _qi(qi) {}

    template <typename T>
    bool operator() (const T* const x,
                     T* residual) const
    {
        T qx[4] = {x[0], x[1], x[2], x[3]};
        T tx[4] = {T(0.0), x[4], x[5], x[6]};
        T tb[4] = {T(0.0), x[7], x[8], x[9]};

        residual[0] = T(
                    qx[0] * (_ti[3] - _tj[3]) + qx[0] * tx[3] - qx[1] * tx[2] + qx[2] * tx[1]
                - qx[2] * (_ti[1] + _tj[1]) + qx[1] * (_ti[2] + _tj[2])
                - tb[1] * (qx[2] * sigma3(_qi) + qx[0] * sigma5(_qi) - qx[1] * sigma7(_qi))
                + tb[2] * (qx[1] * sigma2(_qi) + qx[0] * sigma9(_qi) + qx[2] * sigma4(_qi))
                - tb[3] * (qx[1] * sigma6(_qi) - qx[0] * sigma1(_qi) + qx[2] * sigma8(_qi))
                );

        return true;
    }

    const Eigen::Vector4d _ti, _tj, _qi;
};


struct PENALTY {
    PENALTY () {}

    template <typename T>
    bool operator() (const T* const x,
                     T* residual) const
    {
        T qx[4] = {x[0], x[1], x[2], x[3]};
        T qTq = qx[0] * qx[0] + qx[1] * qx[1] + qx[2] * qx[2] + qx[3] * qx[3];
        residual[0] = T( double(sqrt(lamda)) * (1.0 - qTq ) );

        return true;

    }

};

// EyeInHandCalibration class
class EyeInHandCalibration {
public:
    EyeInHandCalibration(const std::vector<Eigen::Vector4d>& Tjs,
                       const std::vector<Eigen::Vector4d>& Tis,
                       const std::vector<Eigen::Vector4d>& Qis)  : TJs(Tjs), TIs(Tis), QIs(Qis) {}

    void initialize(const Eigen::Vector4d& Qx, 
                    const Eigen::Vector3d& Tx, 
                    const Eigen::Vector3d& Tb); // Ensure this matches the implementation

    void setupOptimizationProblem();
    bool solveOptimizationProblem();
    void displayResults();
    std::array<double, 4> returnQx();
    std::array<double, 3> returnTx();
    std::array<double, 3> returnTb();

private:
    std::vector<Eigen::Vector4d> TJs;  // ICP translations as pure imaginary quaternion (0;x;y;z)
    std::vector<Eigen::Vector4d> TIs;  // TF translations as pure imaginary quaternion (0;x;y;z)
    std::vector<Eigen::Vector4d> QIs;  // TF rotations as quaternion
    double x[10];  // Optimization variables
    ceres::Problem problem;
};

#endif // EyeInHandCalibration_H
