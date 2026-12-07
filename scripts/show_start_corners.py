#!/usr/bin/env python3
"""Overlay a recorder run's starting corners on the live camera image (read-only, no commands)."""

import argparse
import csv
import os

import cv2
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV = os.path.join(ROOT, "runs", "recorder_ibvs_classic_20260602_144907.csv")


def first_row(path):
    with open(path) as f:
        for row in csv.DictReader(f):
            if any(float(row["q%d" % i]) != 0.0 for i in range(6)):
                return row
    raise RuntimeError("no valid row in %s" % path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", default=DEFAULT_CSV)
    parser.add_argument("--topic", default="/camera/color/image_raw")
    args = parser.parse_args(rospy.myargv()[1:])

    row = first_row(args.csv)
    start = [(float(row["u%d" % i]), float(row["v%d" % i])) for i in range(4)]
    desired = [(float(row["u%d_des" % i]), float(row["v%d_des" % i])) for i in range(4)]
    print("start corners:", [(round(u, 1), round(v, 1)) for u, v in start])

    bridge = CvBridge()
    latest = {"img": None}
    rospy.init_node("show_start_corners", anonymous=True)
    rospy.Subscriber(args.topic, Image, lambda m: latest.update(img=bridge.imgmsg_to_cv2(m, "bgr8")), queue_size=1)

    while not rospy.is_shutdown():
        img = latest["img"]
        if img is not None:
            img = img.copy()
            for i, (u, v) in enumerate(start):
                cv2.circle(img, (int(round(u)), int(round(v))), 6, (0, 255, 0), 2)
                cv2.putText(img, "p%d" % i, (int(u) + 8, int(v) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            for u, v in desired:
                cv2.drawMarker(img, (int(round(u)), int(round(v))), (0, 0, 0), cv2.MARKER_CROSS, 12, 2)
            cv2.imshow("start corners (green) / desired (black)", img)
        if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
