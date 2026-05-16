"""
Camera Diagnostics Script
Check what cameras are available and accessible on your system
"""

import cv2
import sys

print("=" * 60)
print("CAMERA DIAGNOSTIC TOOL")
print("=" * 60)

print("\nTesting camera indices 0-9...\n")

found_cameras = []

for idx in range(10):
    print(f"[Testing] Camera index {idx}...")
    try:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            # Try to read a frame
            ret, frame = cap.read()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                print(f"  ✓ SUCCESS: Camera {idx} is working! Resolution: {w}×{h}")
                found_cameras.append((idx, w, h, "Working"))
            else:
                print(f"  ! WARNING: Camera {idx} opened but no frames. It may be in use by another app.")
                found_cameras.append((idx, 0, 0, "No frames"))
            cap.release()
        else:
            print(f"  ✗ Not available")
    except Exception as e:
        print(f"  ✗ Error: {e}")

print("\n" + "=" * 60)
print("RESULTS:")
print("=" * 60)

if found_cameras:
    print(f"\nFound {len(found_cameras)} camera(s):\n")
    for idx, w, h, status in found_cameras:
        if w > 0:
            print(f"  • Camera {idx}: {w}×{h} ({status})")
        else:
            print(f"  • Camera {idx}: {status}")
    
    # Try to use the first working camera
    working = [c for c in found_cameras if c[3] == "Working"]
    if working:
        idx = working[0][0]
        print(f"\n✓ Use camera index {idx} in your application")
    else:
        print("\n⚠ No fully working cameras found!")
        print("  Possible issues:")
        print("  1. Cameras are in use by another application (Zoom, Teams, Discord, etc.)")
        print("  2. Camera drivers need updating")
        print("  3. Camera permissions need to be granted")
else:
    print("\n✗ NO CAMERAS FOUND!")
    print("\nTroubleshooting steps:")
    print("  1. Check if your webcam is physically connected")
    print("  2. Check Device Manager for camera drivers")
    print("  3. Try restarting your computer")
    print("  4. Check for driver updates from manufacturer")
    print("  5. Try a USB camera instead of built-in")

print("\n" + "=" * 60)
