import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision # Tasks vision module contains task related to image and vedio inputs
from mediapipe.tasks.python import text # Tasks text module contains task related to text string inputs

model_path = r"C:\Users\Sekaran\OneDrive\Desktop\gesture-recognition\gesture_recognizer.task"
base_option = python.BaseOptions(model_asset_path = model_path)

BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GesturerecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
GestureRecognizerResult = mp.tasks.vision.GestureRecognizerResult
VisionRunningMode = mp.tasks.vision.RunningMode

def print_result(result: GestureRecognizerResult, output_image: mp.Image, timestamp_ms : int):
    print('gesture recognizer result: {}'.format(result))

options = GesturerecognizerOptions(
    base_options = base_option,
    running_mode = VisionRunningMode.LIVE_STREAM,
    result_callback = print_result
)

def open_cam():
    
    try: 
        while True:
            ret,frame = cap.read()
            if not ret:
                print("Can't receive frame (stream end?). Exiting ...")
                break
            yield frame            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:       
        cap.release()
        cv2.destroyAllWindows()

with GestureRecognizer.create_from_options(options) as recognizer:
    #initialize webcam and capture frames
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        exit()
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture frame.")
        cap.release()
        exit()
    # the captured frames are in BGR format, convert it to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # wrap the image into a mp_image object
    mp_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = rgb_frame)

    #define timestamp in milliseconds
    frame_timestamp_ms = int(time.time() * 1000)
    recognizer.recognize_async(mp_image, frame_timestamp_ms)
