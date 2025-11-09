import argparse
import cv2
import sys
import os
import numpy as np
import pandas as pd
from datetime import datetime
import threading

try:
    from tkinter import Tk, Button, Label, filedialog, messagebox
    HAVE_TKINTER = True
except Exception:
    HAVE_TKINTER = False

try:
    from PIL import Image
    HAVE_PIL = True
except Exception:
    Image = None
    HAVE_PIL = False

try:
    import easyocr
    HAVE_EASYOCR = True
except Exception:
    easyocr = None
    HAVE_EASYOCR = False

try:
    import pytesseract
    HAVE_PYTESSERACT = True
except Exception:
    pytesseract = None
    HAVE_PYTESSERACT = False

try:
    import imutils
    HAVE_IMUTILS = True
except Exception:
    imutils = None
    HAVE_IMUTILS = False

CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml'
OCR_LANGS = ['en', 'hi']
MIN_PLATE_AREA = 1000
LOG_FILE = 'plates_log.csv'

def imutils_resize(image, width=None, height=None):
    if HAVE_IMUTILS:
        return imutils.resize(image, width=width, height=height)
    (h, w) = image.shape[:2]
    if width is None and height is None:
        return image
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))
    return cv2.resize(image, dim, interpolation=cv2.INTER_AREA)

def build_reader():
    if HAVE_EASYOCR:
        try:
            reader = easyocr.Reader(OCR_LANGS, gpu=False)
            return reader, 'easyocr'
        except Exception:
            pass
    if HAVE_PYTESSERACT and HAVE_PIL:
        return None, 'pytesseract'
    return None, None

def ocr_plate(reader_obj, backend, plate_img):
    if backend == 'easyocr' and reader_obj is not None:
        if len(plate_img.shape) == 2:
            rgb = cv2.cvtColor(plate_img, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(plate_img, cv2.COLOR_BGR2RGB)
        try:
            results = reader_obj.readtext(rgb, detail=1)
            if not results:
                return '', 0.0
            results_sorted = sorted(results, key=lambda r: r[2], reverse=True)
            text = results_sorted[0][1]
            conf = float(results_sorted[0][2])
            cleaned = ''.join(ch for ch in text if ch.isalnum() or ch in '-_ ').strip()
            return cleaned, conf
        except Exception:
            return '', 0.0
    if backend == 'pytesseract' and HAVE_PYTESSERACT and HAVE_PIL:
        try:
            if len(plate_img.shape) == 3:
                pil = Image.fromarray(cv2.cvtColor(plate_img, cv2.COLOR_BGR2RGB))
            else:
                pil = Image.fromarray(plate_img)
            raw = pytesseract.image_to_string(pil, lang='eng')
            cleaned = ''.join(ch for ch in raw if ch.isalnum() or ch in '-_ ').strip()
            return cleaned, 0.0
        except Exception:
            return '', 0.0
    return '', 0.0

def preprocess_plate(plate_gray):
    h, w = plate_gray.shape[:2]
    scale = 300 / max(w, 1)
    plate = cv2.resize(plate_gray, (int(w*scale), int(h*scale)))
    plate = cv2.bilateralFilter(plate, 9, 75, 75)
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        plate = clahe.apply(plate)
    except Exception:
        pass
    thresh = cv2.adaptiveThreshold(plate, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    return plate, thresh

def log_plate(text, conf):
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    df = pd.DataFrame([[ts, text, conf]], columns=['Timestamp', 'PlateText', 'Confidence'])
    try:
        header = not os.path.exists(LOG_FILE)
        df.to_csv(LOG_FILE, mode='a', header=header, index=False)
    except Exception:
        pass

def process_frame(frame, plate_cascade, reader_obj, backend):
    frame_disp = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    plates = plate_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 20))
    detections = []
    for (x, y, w, h) in plates:
        if w*h < MIN_PLATE_AREA:
            continue
        pad_w, pad_h = int(w*0.05), int(h*0.15)
        x1, y1 = max(0, x-pad_w), max(0, y-pad_h)
        x2, y2 = min(frame.shape[1], x+w+pad_w), min(frame.shape[0], y+h+pad_h)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        gray_plate = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        pre_gray, pre_thresh = preprocess_plate(gray_plate)
        text, conf = ocr_plate(reader_obj, backend, pre_gray)
        if conf < 0.35:
            text2, conf2 = ocr_plate(reader_obj, backend, pre_thresh)
            if conf2 > conf:
                text, conf = text2, conf2
        if text:
            log_plate(text, conf)
        detections.append({'rect': (x1, y1, x2, y2), 'text': text, 'conf': float(conf)})
        cv2.rectangle(frame_disp, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{text} ({conf:.2f})" if text else f"Plate ({conf:.2f})"
        cv2.putText(frame_disp, label, (x1, max(10, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    return frame_disp, detections

if HAVE_TKINTER:
    class PlateDetectorGUI:
        def __init__(self):
            self.window = Tk()
            self.window.title("Indian Number Plate Detector")
            self.window.geometry("420x260")
            Label(self.window, text="Select Input Source", font=("Arial", 16, "bold"), pady=15).pack()
            Button(self.window, text="📸 Use Webcam", font=("Arial", 14), command=self.start_webcam).pack(pady=8)
            Button(self.window, text="🖼️ Select Image", font=("Arial", 14), command=self.select_image).pack(pady=8)
            Button(self.window, text="Exit", font=("Arial", 12), command=self.window.destroy).pack(pady=10)
            self.reader_obj, self.backend = build_reader()
            if self.backend is None:
                print("No OCR backend available. Install easyocr or pytesseract+Tesseract to enable OCR.")
            self.window.mainloop()

        def start_webcam(self):
            threading.Thread(target=self.run_detector, args=('0',), daemon=True).start()

        def select_image(self):
            filepath = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
            if filepath:
                threading.Thread(target=self.run_detector, args=(filepath,), daemon=True).start()

        def run_detector(self, source):
            plate_cascade = cv2.CascadeClassifier(CASCADE_PATH)
            if plate_cascade.empty():
                messagebox.showerror('Error', f'Could not load cascade XML: {CASCADE_PATH}')
                return
            use_cam = str(source).isdigit()
            if use_cam:
                cap = cv2.VideoCapture(int(source))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame = imutils_resize(frame, width=960)
                    frame_out, _ = process_frame(frame, plate_cascade, self.reader_obj, self.backend)
                    cv2.imshow('License Plate Detector (India)', frame_out)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                cap.release()
                cv2.destroyAllWindows()
            else:
                image = cv2.imread(source)
                if image is None:
                    messagebox.showerror('Error', 'Cannot open image')
                    return
                image = imutils_resize(image, width=1280)
                frame_out, detections = process_frame(image, plate_cascade, self.reader_obj, self.backend)
                cv2.imshow('License Plate Detector - Image', frame_out)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
                if detections:
                    msg = "Detected Plates:\n" + "\n".join([f"{d['text']} ({d['conf']:.2f})" for d in detections])
                else:
                    msg = "No plates detected."
                messagebox.showinfo('Detection Results', msg)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Indian License Plate Detection + OCR (robust)')
    parser.add_argument('--source', type=str, default=None, help='0 for webcam or path to image file')
    parser.add_argument('--no-gui', action='store_true', help='Run in CLI mode (no GUI)')
    parser.add_argument('--test', action='store_true', help='Run self-tests')
    args = parser.parse_args()

    reader_obj, backend = build_reader()

    if args.test:
        plate_cascade = cv2.CascadeClassifier(CASCADE_PATH)
        if plate_cascade.empty():
            print('FAIL: Cascade XML could not be loaded. Check CASCADE_PATH:', CASCADE_PATH)
        else:
            print('PASS: Cascade XML loaded.')
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        try:
            out, det = process_frame(blank, plate_cascade, reader_obj, backend)
            print('PASS: process_frame executed. Detections:', det)
        except Exception as e:
            print('FAIL: process_frame raised exception:', e)
        print('HAVE_TKINTER =', HAVE_TKINTER)
        if HAVE_TKINTER:
            print('Tkinter available — GUI mode supported')
        else:
            print('Tkinter not available — run with --no-gui (CLI mode)')
        print('OCR backend:', backend)
        sys.exit(0)

    want_gui = (not args.no_gui) and HAVE_TKINTER and (args.source is None)

    if want_gui:
        PlateDetectorGUI()
        sys.exit(0)

    plate_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if plate_cascade.empty():
        print('ERROR: Could not load cascade XML. Update CASCADE_PATH to a valid cascade file.')
        sys.exit(1)

    source = args.source if args.source is not None else '0'
    use_cam = str(source).isdigit()

    if use_cam:
        cap = cv2.VideoCapture(int(source))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        while True:
            ret, frame = cap.read()
            if not ret:
                print('ERROR: cannot read frame from webcam')
                break
            frame = imutils_resize(frame, width=960)
            frame_out, _ = process_frame(frame, plate_cascade, reader_obj, backend)
            cv2.imshow('License Plate Detector (India)', frame_out)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        image = cv2.imread(source)
        if image is None:
            print('ERROR: Cannot read the image file:', source)
            sys.exit(1)
        image = imutils_resize(image, width=1280)
        frame_out, detections = process_frame(image, plate_cascade, reader_obj, backend)
        cv2.imshow('License Plate Detector - Image', frame_out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        print('Detections:', detections)
