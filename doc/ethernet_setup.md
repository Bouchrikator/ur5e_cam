# Ethernet Setup: PC ↔ UR5 Direct Connection

> **Note on robot model.** The real robot used here is a **UR5** (CB-Series
> controller, *not* a UR5e). Although the workspace is named `ur5e_cam` and
> the Gazebo simulation uses a UR5e model, **every command in this document
> targets a real UR5**. The driver launch file is `ur5_bringup.launch`
> (not `ur5e_bringup.launch`), and the kinematics calibration was generated
> against the UR5 controller at `192.168.1.133`.

## Hardware
- Ethernet cable (Cat5e or Cat6) from the **UR5 controller box** to the **PC**
  (host port: `enp4s0`)
- Direct connection — no router or switch required

## UR5 Teach Pendant Configuration
1. Go to **Setup → Network**
2. Set **Static Address**:
   - IP: `192.168.1.133`
   - Subnet: `255.255.255.0`
   - Gateway: `0.0.0.0` (or leave empty)
3. Press **Apply**

## PC Configuration (Ubuntu)

### Option A: Command Line (temporary, resets on reboot)
```bash
sudo ip link set enp4s0 up
sudo ip addr add 192.168.1.10/24 dev enp4s0
```

### Option B: GUI (persistent)
1. Open **Settings → Network → Wired**
2. Click the gear icon on the wired connection
3. Go to **IPv4** tab
4. Set Method: **Manual**
5. Add address:
   - Address: `192.168.1.10`
   - Netmask: `255.255.255.0`
   - Gateway: leave empty
6. Click **Apply**
7. Toggle the connection **Off** then **On**

### Option C: Netplan (persistent, server-style)
```bash
sudo nano /etc/netplan/01-ur5-ethernet.yaml
```
```yaml
network:
  version: 2
  ethernets:
    enp4s0:
      dhcp4: no
      addresses:
        - 192.168.1.10/24
```
```bash
sudo netplan apply
```

## Verify Connection
```bash
# Check interface is UP
ip addr show enp4s0

# Should show: state UP and inet 192.168.1.10/24

# Ping robot
ping 192.168.1.133
```

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `state DOWN` / `NO-CARRIER` | Cable not plugged in or bad cable. Try a different one. |
| `state UP` but ping fails | Wrong IP subnet. Make sure both are `192.168.1.x/24`. |
| Interface not found | Run `ip link` to list all interfaces. Name might differ. |
| IP resets after reboot | Use Option B (GUI) or Option C (Netplan) for persistence. |

## Launch Robot Driver (real UR5)
```bash
source ~/ur5e_cam/devel/setup.bash
roslaunch ur_robot_driver ur5_bringup.launch \
    robot_ip:=192.168.1.133 \
    kinematics_config:=/home/boucherikator/my_robot_calibration.yaml
```
Then start the **External Control** program on the teach pendant.

## One-Shot Boot (driver + RViz/MoveIt + RealSense)
For the typical workflow — bring the UR5 online, open RViz with MoveIt motion
planning, and start the wrist-mounted RealSense D435 — use the helper script:

```bash
bash ~/ur5e_cam/scripts/boot_ur5_real.sh
```

It verifies the Ethernet link, pings the controller, then opens a separate
terminal tab for `ur5_bringup`, `ur5_moveit_config moveit_planning_execution`,
and `realsense2_camera rs_camera.launch`. See the **Boot the Real UR5**
section in the project [README.md](../README.md) for details and overrides.
