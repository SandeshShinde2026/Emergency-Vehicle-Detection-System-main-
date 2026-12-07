"""Unit tests for Emergency Vehicle Detection System."""

from __future__ import annotations

import importlib
import os
import sys
import types
import typing
import unittest
from typing import List, Tuple
from unittest.mock import MagicMock, patch

import config
from signal_controller import SignalController


def _make_fake_numpy_and_cv2():
    """Create lightweight fake numpy/cv2/tf modules when running without heavy deps."""
    fake_np = types.ModuleType("numpy")

    class FakeArray:
        def __init__(self, shape=(480, 640, 3), data=None):
            self.shape = shape
            self._data = data

        def __getitem__(self, item):
            if isinstance(item, tuple) and len(item) >= 2:
                y_sl, x_sl = item[0], item[1]
                y_start = (y_sl.start or 0) if isinstance(y_sl, slice) else 0
                x_start = (x_sl.start or 0) if isinstance(x_sl, slice) else 0
                h = (y_sl.stop - y_start) if isinstance(y_sl, slice) and y_sl.stop is not None else self.shape[0]
                w = (x_sl.stop - x_start) if isinstance(x_sl, slice) and x_sl.stop is not None else self.shape[1]
                c = self.shape[2:] if len(self.shape) > 2 else ()
                return FakeArray((max(h, 1), max(w, 1), *c))
            return FakeArray(self.shape)

        def copy(self):
            return FakeArray(self.shape, self._data)

        def astype(self, _dtype):
            return self

        def numpy(self):
            return self

    fake_np.ndarray = FakeArray
    fake_np.float32 = float
    fake_np.uint8 = int
    fake_np.array = lambda x: x
    fake_np.count_nonzero = lambda x: 0
    fake_np.var = lambda x: 1000.0
    fake_np.mean = lambda x: 10.0

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.COLOR_BGR2RGB = 1
    fake_cv2.COLOR_BGR2HSV = 2
    fake_cv2.COLOR_BGR2GRAY = 3
    fake_cv2.INTER_LINEAR = 1
    fake_cv2.INTER_CUBIC = 2
    fake_cv2.THRESH_BINARY = 0
    fake_cv2.THRESH_OTSU = 8
    fake_cv2.FONT_HERSHEY_SIMPLEX = 0
    fake_cv2.FONT_HERSHEY_DUPLEX = 1
    fake_cv2.LINE_AA = 16
    fake_cv2.CAP_PROP_FRAME_WIDTH = 3
    fake_cv2.CAP_PROP_FRAME_HEIGHT = 4
    fake_cv2.CAP_PROP_FPS = 5

    fake_cv2.cvtColor = lambda img, _code: FakeArray(img.shape)
    fake_cv2.resize = lambda img, dsize, interpolation=None: FakeArray((dsize[1], dsize[0], 3))
    fake_cv2.inRange = lambda hsv, lo, hi: FakeArray(hsv.shape[:2])
    fake_cv2.bitwise_or = lambda a, b: a
    fake_cv2.countNonZero = lambda mask: 0
    fake_cv2.Canny = lambda gray, lo, hi: FakeArray(gray.shape[:2])
    fake_cv2.GaussianBlur = lambda gray, k, s: gray
    fake_cv2.threshold = lambda img, a, b, c: (0, img)
    fake_cv2.createCLAHE = lambda clipLimit=2.0, tileGridSize=(8, 8): types.SimpleNamespace(apply=lambda g: g)
    fake_cv2.rectangle = MagicMock()
    fake_cv2.circle = MagicMock()
    fake_cv2.putText = MagicMock()
    fake_cv2.addWeighted = MagicMock()
    fake_cv2.getTextSize = lambda text, f, s, t: ((len(text) * 8, 12), 4)
    fake_cv2.VideoCapture = MagicMock()

    fake_tf = types.ModuleType("tensorflow")
    fake_tf.uint8 = "uint8"
    fake_tf.cast = lambda x, _t: x
    fake_tf.expand_dims = lambda x, _axis: x
    fake_tf.saved_model = types.SimpleNamespace(load=MagicMock(), save=MagicMock())

    fake_hub = types.ModuleType("tensorflow_hub")
    fake_hub.load = MagicMock()

    fake_tess = types.ModuleType("pytesseract")
    fake_tess.pytesseract = types.SimpleNamespace(tesseract_cmd="")
    fake_tess.image_to_string = MagicMock(return_value="")

    return fake_np, fake_cv2, fake_tf, fake_hub, fake_tess, FakeArray


class SignalControllerTests(unittest.TestCase):
    def test_video_time_clock_expiration(self):
        sc = SignalController()
        self.assertEqual(sc.state, SignalController.RED)
        self.assertEqual(sc.time_remaining(), 0.0)

        sc.trigger(now=10.0)
        self.assertTrue(sc.is_green)
        self.assertAlmostEqual(sc.time_remaining(), float(config.GREEN_DURATION_SECONDS))

        sc.tick(now=12.5)
        self.assertTrue(sc.is_green)
        self.assertAlmostEqual(sc.time_remaining(), config.GREEN_DURATION_SECONDS - 2.5)

        sc.tick(now=10.0 + config.GREEN_DURATION_SECONDS)
        self.assertEqual(sc.state, SignalController.RED)
        self.assertEqual(sc.time_remaining(), 0.0)

    def test_monotonic_live_clock(self):
        sc = SignalController()
        with patch("signal_controller.time.monotonic", side_effect=[100.0, 102.0, 106.0]):
            sc.trigger()
            self.assertTrue(sc.is_green)
            sc.tick()
            self.assertTrue(sc.is_green)
            sc.tick()
            self.assertEqual(sc.state, SignalController.RED)


class DetectorAndClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fake_np, cls.fake_cv2, cls.fake_tf, cls.fake_hub, cls.fake_tess, cls.FakeArray = (
            _make_fake_numpy_and_cv2()
        )
        cls._orig_modules = {
            name: sys.modules.get(name)
            for name in ("numpy", "cv2", "tensorflow", "tensorflow_hub", "pytesseract")
        }
        sys.modules["numpy"] = cls.fake_np
        sys.modules["cv2"] = cls.fake_cv2
        sys.modules["tensorflow"] = cls.fake_tf
        sys.modules["tensorflow_hub"] = cls.fake_hub
        sys.modules["pytesseract"] = cls.fake_tess

        cls.detector = importlib.import_module("detector")
        cls.classifier_mod = importlib.import_module("emergency_classifier")
        cls.ui_mod = importlib.import_module("ui_renderer")
        cls.main_mod = importlib.import_module("main")

    @classmethod
    def tearDownClass(cls):
        for name, mod in cls._orig_modules.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod

    def test_detector_annotation_and_nms(self):
        hints = typing.get_type_hints(self.detector.VehicleDetector.detect, globalns=vars(self.detector))
        self.assertEqual(hints["return"], Tuple[List[self.detector.Detection], float])

        d1 = self.detector.Detection(3, "car", 0.90, (0, 0, 0.5, 0.5), (10, 10, 110, 110))
        d2 = self.detector.Detection(8, "truck", 0.70, (0, 0, 0.5, 0.5), (12, 12, 112, 112))
        d3 = self.detector.Detection(3, "car", 0.80, (0.5, 0.5, 0.9, 0.9), (300, 300, 400, 400))

        kept = self.detector._apply_nms([d2, d3, d1], iou_threshold=0.45)
        self.assertEqual([d.score for d in kept], [0.90, 0.80])

    def test_detector_resizes_to_input_size(self):
        class DummyTensor:
            def __init__(self, arr):
                self._arr = arr

            def numpy(self):
                return self._arr

        model_mock = MagicMock(
            return_value={
                "detection_boxes": DummyTensor([[[0.1, 0.1, 0.5, 0.5], [0.11, 0.11, 0.5, 0.5]]]),
                "detection_classes": DummyTensor([[3, 8]]),
                "detection_scores": DummyTensor([[0.9, 0.8]]),
            }
        )
        with patch.object(self.detector.VehicleDetector, "_load_model", return_value=model_mock), \
             patch.object(self.fake_cv2, "resize", wraps=self.fake_cv2.resize) as resize_spy:
            vd = self.detector.VehicleDetector()
            frame = self.FakeArray((720, 1280, 3))
            dets, inf_time = vd.detect(frame)

        resize_spy.assert_called_once()
        self.assertEqual(resize_spy.call_args[0][1], tuple(config.INPUT_SIZE))
        self.assertEqual(len(dets), 1)  # overlapping truck suppressed by NMS
        self.assertEqual(dets[0].box_px, (128, 72, 640, 360))
        self.assertGreaterEqual(inf_time, 0.0)

    def test_tesseract_cmd_reads_config(self):
        orig_cmd = config.TESSERACT_CMD
        try:
            config.TESSERACT_CMD = "/custom/tesseract/bin"
            with patch("emergency_classifier.os.path.exists", side_effect=lambda p: p == "/custom/tesseract/bin"):
                resolved = self.classifier_mod._resolve_tesseract_cmd()
                self.assertEqual(resolved, "/custom/tesseract/bin")
                self.classifier_mod.EmergencyClassifier()
                self.assertEqual(self.fake_tess.pytesseract.tesseract_cmd, "/custom/tesseract/bin")
        finally:
            config.TESSERACT_CMD = orig_cmd

    def test_ocr_cache_and_frame_budget(self):
        self.fake_tess.image_to_string.reset_mock()
        self.fake_tess.image_to_string.side_effect = None
        self.fake_tess.image_to_string.return_value = "108 AMBULANCE"

        clf = self.classifier_mod.EmergencyClassifier()
        frame = self.FakeArray((480, 640, 3))
        det = self.detector.Detection(3, "car", 0.85, (0.1, 0.1, 0.5, 0.5), (50, 50, 250, 200))

        clf.begin_frame()
        res1 = clf.classify(frame, det)
        self.assertTrue(res1.is_emergency)
        self.assertEqual(res1.vehicle_type, "ambulance")
        self.assertEqual(self.fake_tess.image_to_string.call_count, 1)

        # Next frame with overlapping box should hit cache and NOT invoke Tesseract
        clf.begin_frame()
        det_moved = self.detector.Detection(3, "car", 0.85, (0.1, 0.1, 0.5, 0.5), (54, 52, 254, 202))
        res2 = clf.classify(frame, det_moved)
        self.assertTrue(res2.is_emergency)
        self.assertEqual(self.fake_tess.image_to_string.call_count, 1)

        # Exceeding OCR_MAX_PER_FRAME in a single frame defers additional OCR calls
        self.fake_tess.image_to_string.reset_mock()
        self.fake_tess.image_to_string.return_value = ""
        clf2 = self.classifier_mod.EmergencyClassifier()
        clf2.begin_frame()
        for idx in range(config.OCR_MAX_PER_FRAME + 2):
            x = idx * 120
            d = self.detector.Detection(3, "car", 0.85, (0, 0, 0.3, 0.3), (x, 10, x + 100, 110))
            clf2.classify(frame, d)
        self.assertEqual(self.fake_tess.image_to_string.call_count, config.OCR_MAX_PER_FRAME)

    def test_green_cross_and_emergency_threshold(self):
        self.fake_tess.image_to_string.reset_mock()
        self.fake_tess.image_to_string.return_value = ""

        clf = self.classifier_mod.EmergencyClassifier()
        frame = self.FakeArray((480, 640, 3))
        det = self.detector.Detection(3, "car", 0.90, (0.1, 0.1, 0.5, 0.5), (100, 100, 260, 200))

        # Return 15% green cross pixels, 60% white, 70% near-white, 20% orange -> ambulance
        def fake_colour_ratio(_hsv, lower1, _upper1, _total, lower2=None, upper2=None):
            if lower1 == config.GREEN_CROSS_LOWER:
                return 0.15
            if lower1 == config.WHITE_LOWER:
                return 0.60
            if lower1 == config.NEAR_WHITE_LOWER:
                return 0.70
            if lower1 == config.ORANGE_LOWER:
                return 0.20
            return 0.0

        with patch.object(clf, "_colour_ratio", side_effect=fake_colour_ratio):
            clf.begin_frame()
            res = clf.classify(frame, det)
            self.assertIn("green_cross", res.features)
            self.assertEqual(res.features["green_cross"], 0.15)
            self.assertTrue(res.is_emergency)
            self.assertEqual(res.vehicle_type, "ambulance")

            # Raising EMERGENCY_SCORE_THRESHOLD above the score blocks emergency status
            orig_thresh = config.EMERGENCY_SCORE_THRESHOLD
            try:
                config.EMERGENCY_SCORE_THRESHOLD = 0.99
                clf_blocked = self.classifier_mod.EmergencyClassifier()
                clf_blocked.begin_frame()
                res_blocked = clf_blocked.classify(frame, det)
                self.assertFalse(res_blocked.is_emergency)
                self.assertEqual(res_blocked.vehicle_type, "normal")
            finally:
                config.EMERGENCY_SCORE_THRESHOLD = orig_thresh

        # Solid green car (> GREEN_CROSS_MAX_RATIO) should not receive green-cross credit
        clf_green = self.classifier_mod.EmergencyClassifier()
        with patch.object(
            clf_green,
            "_colour_ratio",
            side_effect=lambda _h, l1, _u1, _t, lower2=None, upper2=None: (
                0.70 if l1 == config.GREEN_CROSS_LOWER else 0.0
            ),
        ):
            clf_green.begin_frame()
            res_green_car = clf_green.classify(frame, det)
            self.assertFalse(res_green_car.is_emergency)

    def test_signal_position_configuration(self):
        sc = SignalController()
        frame = self.FakeArray((480, 640, 3))
        orig_pos = config.SIGNAL_POSITION
        try:
            config.SIGNAL_POSITION = "bottom-left"
            self.fake_cv2.circle.reset_mock()
            self.ui_mod.UIRenderer._draw_signal(frame, sc)
            center = self.fake_cv2.circle.call_args_list[0][0][1]
            self.assertLess(center[0], 320)
            self.assertGreater(center[1], 240)
        finally:
            config.SIGNAL_POSITION = orig_pos

    def test_open_source_live_vs_file(self):
        cap_mock = MagicMock()
        cap_mock.isOpened.return_value = True
        with patch.object(self.fake_cv2, "VideoCapture", return_value=cap_mock):
            _, is_live_cam = self.main_mod.open_source("0")
            _, is_live_rtsp = self.main_mod.open_source("rtsp://example.com/stream")
            _, is_live_file = self.main_mod.open_source("sample.mp4")

        self.assertTrue(is_live_cam)
        self.assertTrue(is_live_rtsp)
        self.assertFalse(is_live_file)

    def test_indian_ambulance_scoring_and_false_positive_guards(self):
        self.fake_tess.image_to_string.reset_mock()
        self.fake_tess.image_to_string.return_value = ""
        clf = self.classifier_mod.EmergencyClassifier()
        frame = self.FakeArray((480, 640, 3))
        det = self.detector.Detection(8, "truck", 0.79, (0.1, 0.1, 0.5, 0.5), (100, 100, 260, 228))

        # Mirrors real Force Traveller ambulance from user screenshot (white + red/yellow/orange)
        def ambulance_ratios(_hsv, lower1, _u1, _t, lower2=None, upper2=None):
            if lower1 == config.WHITE_LOWER:
                return 0.28
            if lower1 == config.NEAR_WHITE_LOWER:
                return 0.43
            if lower1 == config.ORANGE_LOWER:
                return 0.09
            if lower1 == config.RED_LOWER1:
                return 0.05
            if lower1 == config.YELLOW_LOWER:
                return 0.10
            return 0.0

        with patch.object(clf, "_colour_ratio", side_effect=ambulance_ratios):
            clf.begin_frame()
            res = clf.classify(frame, det)
            self.assertTrue(res.is_emergency)
            self.assertEqual(res.vehicle_type, "ambulance")

        # Plain white sedan (no emergency colours) must stay normal
        clf_white = self.classifier_mod.EmergencyClassifier()
        with patch.object(
            clf_white,
            "_colour_ratio",
            side_effect=lambda _h, l1, _u1, _t, lower2=None, upper2=None: (
                0.70 if l1 in (config.WHITE_LOWER, config.NEAR_WHITE_LOWER) else 0.0
            ),
        ):
            clf_white.begin_frame()
            res_car = clf_white.classify(frame, det)
            self.assertFalse(res_car.is_emergency)

        # Solid yellow bus/taxi (no white body) must not classify as ambulance
        clf_yellow = self.classifier_mod.EmergencyClassifier()
        with patch.object(
            clf_yellow,
            "_colour_ratio",
            side_effect=lambda _h, l1, _u1, _t, lower2=None, upper2=None: (
                0.80 if l1 == config.YELLOW_LOWER else 0.0
            ),
        ):
            clf_yellow.begin_frame()
            res_bus = clf_yellow.classify(frame, det)
            self.assertNotEqual(res_bus.vehicle_type, "ambulance")

    def test_mirrored_ocr_keyword_miss_retry_and_hysteresis(self):
        self.fake_tess.image_to_string.reset_mock()
        # Frame 1 miss, Frame 2 miss (within miss TTL=2), Frame 3 retries and sees mirrored hood text
        self.fake_tess.image_to_string.side_effect = ["", "ECNALUBMA"]
        try:
            clf = self.classifier_mod.EmergencyClassifier()
            frame = self.FakeArray((480, 640, 3))
            det = self.detector.Detection(8, "truck", 0.80, (0.1, 0.1, 0.5, 0.5), (100, 100, 260, 220))

            with patch.object(clf, "_colour_ratio", return_value=0.0):
                clf.begin_frame()
                res1 = clf.classify(frame, det)
                self.assertFalse(res1.is_emergency)

                clf.begin_frame()
                res2 = clf.classify(frame, det)  # cached miss -> no Tesseract call
                self.assertFalse(res2.is_emergency)
                self.assertEqual(self.fake_tess.image_to_string.call_count, 1)

                clf.begin_frame()  # miss TTL=2 expired -> retries OCR and hits ECNALUBMA
                res3 = clf.classify(frame, det)
                self.assertTrue(res3.is_emergency)
                self.assertEqual(res3.vehicle_type, "ambulance")
                self.assertEqual(self.fake_tess.image_to_string.call_count, 2)
        finally:
            self.fake_tess.image_to_string.side_effect = None

        # Check Roboflow class names map properly in YOLO_EMERGENCY_CLASSES
        self.assertEqual(config.YOLO_EMERGENCY_CLASSES["ambulance_on"], "ambulance")
        self.assertEqual(config.YOLO_EMERGENCY_CLASSES["ambulance_off"], "ambulance")
        self.assertEqual(config.YOLO_EMERGENCY_CLASSES["firetruck_on"], "fire_truck")
        self.assertEqual(config.YOLO_EMERGENCY_CLASSES["firetruck_off"], "fire_truck")

        # Hybrid YOLO verification rejects normal dark car misclassified as firetruck_off when enabled
        clf_verify = self.classifier_mod.EmergencyClassifier()
        det_camaro = self.detector.Detection(
            2, "firetruck_off", 0.73, (0.1, 0.1, 0.5, 0.5), (100, 100, 260, 220),
            emergency_hint="fire_truck",
        )
        orig_verify = config.YOLO_VERIFY_WITH_CLASSIFIER
        try:
            config.YOLO_VERIFY_WITH_CLASSIFIER = True
            with patch.object(clf_verify, "_colour_ratio", return_value=0.0):
                clf_verify.begin_frame()
                res_camaro = clf_verify.classify(frame, det_camaro)
                self.assertFalse(res_camaro.is_emergency)
                self.assertEqual(res_camaro.vehicle_type, "normal")

            # Hybrid YOLO verification confirms real red fire truck
            with patch.object(
                clf_verify,
                "_colour_ratio",
                side_effect=lambda _h, l1, _u1, _t, lower2=None, upper2=None: (
                    0.35 if l1 == config.RED_LOWER1 else 0.0
                ),
            ):
                clf_verify.begin_frame()
                res_ft = clf_verify.classify(frame, det_camaro)
                self.assertTrue(res_ft.is_emergency)
                self.assertEqual(res_ft.vehicle_type, "fire_truck")
        finally:
            config.YOLO_VERIFY_WITH_CLASSIFIER = orig_verify

        # Hysteresis holds emergency status when OCR/colour briefly drops on moved box
        clf_hold = self.classifier_mod.EmergencyClassifier()
        det_yolo = self.detector.Detection(
            4, "ambulance_on", 0.91, (0.1, 0.1, 0.5, 0.5), (100, 100, 260, 220),
            emergency_hint="ambulance",
        )
        orig_verify = config.YOLO_VERIFY_WITH_CLASSIFIER
        try:
            config.YOLO_VERIFY_WITH_CLASSIFIER = False
            clf_hold.begin_frame()
            res_direct = clf_hold.classify(frame, det_yolo)
            self.assertTrue(res_direct.is_emergency)
            self.assertEqual(res_direct.vehicle_type, "ambulance")
        finally:
            config.YOLO_VERIFY_WITH_CLASSIFIER = orig_verify

        # Multi-class YOLO normal vehicle (car/bus) bypasses colour heuristics when verify=False
        clf_mc = self.classifier_mod.EmergencyClassifier()
        det_mc_car = self.detector.Detection(
            4, "car", 0.88, (0.1, 0.1, 0.5, 0.5), (100, 100, 260, 220),
            emergency_hint=None,
            from_multiclass_detector=True,
        )
        orig_verify2 = config.YOLO_VERIFY_WITH_CLASSIFIER
        try:
            config.YOLO_VERIFY_WITH_CLASSIFIER = False
            with patch.object(clf_mc, "_colour_ratio", return_value=0.60):
                clf_mc.begin_frame()
                res_mc = clf_mc.classify(frame, det_mc_car)
                self.assertFalse(res_mc.is_emergency)
                self.assertEqual(res_mc.vehicle_type, "normal")
        finally:
            config.YOLO_VERIFY_WITH_CLASSIFIER = orig_verify2

        # Next frame without hint and zero colours stays held by hysteresis
        det_dip = self.detector.Detection(8, "truck", 0.70, (0.1, 0.1, 0.5, 0.5), (102, 102, 262, 222))
        with patch.object(clf_hold, "_colour_ratio", return_value=0.0):
            clf_hold.begin_frame()
            res_held = clf_hold.classify(frame, det_dip)
            self.assertTrue(res_held.is_emergency)
            self.assertEqual(res_held.vehicle_type, "ambulance")


if __name__ == "__main__":
    unittest.main()
