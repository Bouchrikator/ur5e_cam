# ROS EyeInHand Calibration Solver

## Description

Noeud ROS générant un service de calibration à partir d'une série TF d'un robot et de ses transformées capteurs-outil de calibration (**rotation non requise!**)

## Principe

Le but est de réaliser la calibration extrinsèque d'un capteur de vision monté rigidement sur le flange d'un robot, à partir d'une série de prise de vue d'un outil de calibration disposé à un emplacement fixe dont la position est estimé mais pas parfaitement connue. 

Dans notre cas, nous avons testé avec une sphère (=orientation inconnue) pour un profilomètre

Partant de la représentation suivante:

![alt text](EyeInHandCalibration_principe.png "schéma de principe")

On a B la base du Robot, G1 et G2 des positions potentielles du flange dans l'espace, C1 et C2 les positions respectives du capteur de vision. Enfin O, l'emplacement de l'outil de calibration.

prenant le cas de l'état 1, on peut poser l'équation des transformations suivante:

$$ T_{C1G1}  T_{G1B} T_{BO} = T_{C1O} $$

En posant $T_{C1G1} = T_X$, $T_{G1B} = T_i$, $T_{BO} = T_b$ et $T_{C1O} = T_j$; puis en passant aux rotations et translations, on obtient l'équation suivante:

$$ \begin{pmatrix}  R_x & t_x  \\   0 & 1  \end{pmatrix}  \begin{pmatrix} R_i & t_i  \\ 0 & 1 \end{pmatrix} \begin{pmatrix} R_b & t_b  \\ 0 & 1 \end{pmatrix} = \begin{pmatrix} R_j & t_j  \\ 0 & 1 \end{pmatrix} $$

ce qui permet de déduire les 2 équations suivantes:

$$ R_x R_i R_b= R_j $$
$$R_x R_i t_b + R_x t_i + t_x = t_j$$

or $R_x R_i t_b + R_x t_i + t_x = t_j$ contient $R_x$ et $t_x$ que nous cherchons à déterminer, $R_i$, $t_i$ nous sont connus de par les positions robot et $t_x$ est mesuré par notre capteur.

Chaque rotation comporte 4 inconnus et chaque translation 3 inconnus et il nous avons pour inconnues $R_x$, $t_x$ et $t_b$.

Ainsi avec plus de 10 prises de vue de l'outil de calibration, On obtient un système non-linéaire que l'on peut résoudre grâce à l'algorithme d'optimisation proposé dans ce package ROS2.

## install, build and run the image

Pour l'installation
```
git clone git@gitlab.irt-jules-verne.fr:ert_roc/roc_common/outils/ros_eyeinhand_calibration_solver.git
cd ros_eyeinhand_calibration_solver
docker build dockerfile/ -t docker.irtjv.local/recif/ros_eyeinhand_calibration_solver
chmod +x run.sh
./run.sh
```
Le terminal doit retourner:
```
[INFO] [1736518436.567334224] [rclcpp]: Ready to solve calibration

```


Pour les prochains lancement, simplement rentrer dans le dossier `ros_eyeinhand_calibration_solve` puis:

```
./run.sh
```

## Utilisation
Il s'agit d'un service ROS2 standart dont le service est de la forme:

```
# EyeInHandCalibrationSRV.srv

# Request
std_msgs/Float64MultiArray tjs  # Array of transformation
std_msgs/Float64MultiArray tis  # Array of transformation
std_msgs/Float64MultiArray qis  # Array of rotation quaternions
float64[4] qx0  # Initial quaternion
float64[3] tx0  # Initial translation
float64[3] tb0  # Initial translation

---
# Response
float64[4] qx  # Estimated quaternion
float64[3] tx  # Estimated translation
float64[3] tb  # Estimated translation
```

**NOTE:**
- les quaternions sont de la forme $q=[q_w,q_x,q_y,q_z]$
- $t_{is}$ et $t_{js}$ sont de la forme $M_{n*3}$ et $q_{is}$ de la forme $M_{n*4}$ avec $n$ le nombre de prise de vues.


Un cas d'utilisation est disponible dans le projet Recif:

https://gitlab.irt-jules-verne.fr/jdenis/recif_welding/-/blob/main/ros2_profilo_calibration/ros2_profilo_calibration/DoCalibration.py

dans la fonction `call_calibration_solver_service`


## sources
- https://github.com/chinakook/calib_ws
- https://ieeexplore.ieee.org/document/8384652
