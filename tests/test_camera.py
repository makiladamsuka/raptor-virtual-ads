"""
Camera Test Script for Virtual Ad Visualizer
Supports both DroidCam IP stream (Wi-Fi) and Local/Virtual Webcam index (USB/PC Client).
"""

import cv2
import sys

def test_camera(source):
    print(f"Attempting to connect to camera source: {source}")
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera source '{source}'.")
        print("Please check:")
        print("1. If using Wi-Fi URL: Phone and laptop must be on the same Wi-Fi network.")
        print("2. The DroidCam app must be open and active on your mobile phone.")
        print("3. Check that the IP address and port (usually 4747) match what is displayed on the phone.")
        return

    print("[SUCCESS] Camera connected! Press 'q' on the video window to exit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to grab frame.")
            break

        cv2.imshow("Mobile Camera Feed (DroidCam) - Press 'q' to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Camera feed closed.")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        # Check if the argument is a camera index (integer) or URL (string)
        source = int(arg) if arg.isdigit() else arg
    else:
        print("--- Mobile Camera Connection Mode ---")
        print("1. Direct Wi-Fi Stream (e.g., http://<PHONE_IP>:4747/video) [Recommended - No PC client needed]")
        print("2. Device Index (e.g., 0, 1, or 2 for DroidCam Windows Client / USB)")
        choice = input("Enter choice (1 or 2, default is 1): ").strip()
        
        if choice == "2":
            idx = input("Enter camera device index (0, 1, 2... default is 0): ").strip()
            source = int(idx) if idx.isdigit() else 0
        else:
            phone_ip = input("Enter Phone IP from DroidCam app (e.g. 192.168.1.5): ").strip()
            port = input("Enter Port from DroidCam app (default 4747): ").strip() or "4747"
            source = f"http://{phone_ip}:{port}/video"

    test_camera(source)
