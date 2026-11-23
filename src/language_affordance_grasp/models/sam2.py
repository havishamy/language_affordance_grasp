"""SAM2 inference using the pinned Ultralytics source."""


class SAM2Model:
    def __init__(self, args):
        import os, sys
        from pathlib import Path

        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(args.output_dir) / ".config"))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        sys.path.insert(0, str(Path(args.sam_repo).resolve()))
        from ultralytics import SAM
        import inspect

        self.code_source = str(Path(inspect.getfile(SAM)).resolve())
        self.sam = SAM(args.sam_checkpoint)

    def segment(self, image, prediction):
        points = [prediction["point_uv"], *prediction["negative_points_uv"]]
        result = self.sam.predict(
            source=image,
            bboxes=[prediction["bbox_xyxy"]],
            points=[points],
            labels=[[1] + [0] * (len(points) - 1)],
            device=0,
            imgsz=1024,
            conf=0.0,
            verbose=False,
            save=False,
        )[0]
        if result.masks is None or not len(result.masks.data):
            raise ValueError("SAM2 returned no mask")
        selected = int(result.boxes.conf.argmax())
        mask = result.masks.data[selected].cpu().numpy().astype(bool)
        if mask.shape != (image.height, image.width):
            raise ValueError("SAM2 mask shape does not match its source image")
        return mask, float(result.boxes.conf[selected])
