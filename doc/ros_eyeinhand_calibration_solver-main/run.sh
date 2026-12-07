touch /tmp/.docker.xauth
XAUTH=/tmp/.docker.xauth
xauth nlist :0 | sed -e 's/^..../ffff/' | xauth -f $XAUTH nmerge -	

parent_path=$( cd "$(dirname "${BASH_SOURCE[0]}")" ; pwd -P )
echo "$parent_path"


docker run -it --rm \
	-e DISPLAY=${DISPLAY} \
	-e ROS_DOMAIN_ID=${ROS_DOMAIN_ID} \
	-v /tmp/.X11-unix:/tmp/.X11-unix \
	-v $XAUTH:/root/.Xauthority \
	--workdir="/home/devel/ros_ws/" \
	-v $parent_path/docker_ws/:/home/devel/ros_ws/ \
	docker.irtjv.local/recif/ros_eyeinhand_calibration_solver

