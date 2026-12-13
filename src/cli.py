import argparse
import json
import logging


def main():
    parser = argparse.ArgumentParser(description='ITS image density proxy pipeline')
    subs = parser.add_subparsers(dest='command',required=True)
    subs.add_parser('init-db')
    p = subs.add_parser('ingest'); p.add_argument('--limit-per-source',type=int)
    p = subs.add_parser('ingest-videos'); p.add_argument('--videos-root'); p.add_argument('--gt-csv')
    p = subs.add_parser('autolabel-ds'); p.add_argument('--weights',default='yolo11n.pt'); p.add_argument('--conf',type=float,default=.25); p.add_argument('--limit',type=int)
    p = subs.add_parser('compute-labels'); p.add_argument('--rule-version',default='v1_pcu_area')
    p = subs.add_parser('export-review'); p.add_argument('--output',required=True); p.add_argument('--rule-version',default='v1_pcu_area'); p.add_argument('--limit',type=int,default=300)
    p = subs.add_parser('import-review'); p.add_argument('--input',required=True); p.add_argument('--reviewer',required=True); p.add_argument('--rule-version',default='v1_pcu_area')
    p = subs.add_parser('review-ui'); p.add_argument('--rule-version',default='v1_pcu_area'); p.add_argument('--port',type=int,default=8765)
    p = subs.add_parser('split-export'); p.add_argument('--split-version',default='v1_group_frame'); p.add_argument('--strategy',choices=['group_frame','group_camera'],default='group_frame'); p.add_argument('--rule-version',default='v1_pcu_area')
    p = subs.add_parser('train'); p.add_argument('--split-version',required=True); p.add_argument('--backbone',default='mobilenet_v3_small'); p.add_argument('--epochs',type=int,default=5); p.add_argument('--batch-size',type=int,default=32); p.add_argument('--max-train-samples',type=int); p.add_argument('--freeze-backbone',action='store_true'); p.add_argument('--run-name'); p.add_argument('--seed',type=int); p.add_argument('--img-size',type=int,default=224)
    p = subs.add_parser('evaluate'); p.add_argument('--checkpoint',required=True); p.add_argument('--split-version',required=True); p.add_argument('--eval-split',default='test'); p.add_argument('--rule-version',default='v1_pcu_area')
    p = subs.add_parser('predict'); p.add_argument('--checkpoint',required=True); p.add_argument('--image',required=True)
    p = subs.add_parser('export-yolo'); p.add_argument('--split-version',required=True); p.add_argument('--output'); p.add_argument('--limit-per-split',type=int); p.add_argument('--copy-images',action='store_true')
    p = subs.add_parser('import-coco-drone'); p.add_argument('--coco-json',required=True); p.add_argument('--frames-root',required=True); p.add_argument('--output',required=True); p.add_argument('--split-name',default='train'); p.add_argument('--limit',type=int)
    p = subs.add_parser('train-hybrid'); p.add_argument('--split-version',default='v1_full'); p.add_argument('--rule-version',default='v1_pcu_area'); p.add_argument('--epochs',type=int,default=25); p.add_argument('--seed',type=int,default=42); p.add_argument('--run-name',default='default')
    p = subs.add_parser('predict-image'); p.add_argument('--input',required=True); p.add_argument('--weights'); p.add_argument('--roi'); p.add_argument('--preset',choices=['cctv','drone']); p.add_argument('--imgsz',type=int); p.add_argument('--hybrid-checkpoint'); p.add_argument('--cnn-checkpoint'); p.add_argument('--save-vis'); p.add_argument('--save-db',action='store_true')
    p = subs.add_parser('predict-video'); p.add_argument('--input',required=True); p.add_argument('--weights'); p.add_argument('--roi'); p.add_argument('--preset',choices=['cctv','drone']); p.add_argument('--imgsz',type=int); p.add_argument('--fps',type=float); p.add_argument('--tracker'); p.add_argument('--confirm-sec',type=float); p.add_argument('--max-seconds',type=float); p.add_argument('--save-vis'); p.add_argument('--save-db',action='store_true')
    p = subs.add_parser('evaluate-video'); p.add_argument('--manifest',required=True); p.add_argument('--weights'); p.add_argument('--roi'); p.add_argument('--fps',type=float); p.add_argument('--confirm-sec',type=float)
    p = subs.add_parser('evaluate-hybrid'); p.add_argument('--split-version',required=True); p.add_argument('--eval-split',default='external_test'); p.add_argument('--hybrid-checkpoint',required=True); p.add_argument('--weights')
    p = subs.add_parser('app-ui'); p.add_argument('--port',type=int,default=8780); p.add_argument('--weights'); p.add_argument('--hybrid-checkpoint')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    if args.command == 'init-db':
        from .db import init_db
        init_db(); result = 'database initialized'
    elif args.command == 'ingest':
        from .data.ingest import ingest
        result = ingest(args.limit_per_source)
    elif args.command == 'ingest-videos':
        from .data.ingest_videos import ingest_videos
        result = ingest_videos(args.videos_root, args.gt_csv)
    elif args.command == 'autolabel-ds':
        from .data.autolabel_ds import autolabel_ds
        result = autolabel_ds(args.weights,args.conf,args.limit)
    elif args.command == 'compute-labels':
        from .data.labeling import compute_labels
        result = compute_labels(args.rule_version)
    elif args.command == 'export-review':
        from .data.autolabel_ds import export_review
        result = export_review(args.output,args.rule_version,args.limit)
    elif args.command == 'import-review':
        from .data.autolabel_ds import import_review
        result = import_review(args.input,args.reviewer,args.rule_version)
    elif args.command == 'review-ui':
        from .review.server import serve

        serve(args.rule_version,args.port)
        return
    elif args.command == 'split-export':
        from .data.split_export import split_export
        result = split_export(args.split_version,args.strategy,args.rule_version)
    elif args.command == 'train':
        from .models.train import train
        result = str(train(args.split_version,args.backbone,args.epochs,args.batch_size,args.max_train_samples,args.freeze_backbone,args.run_name,args.seed,args.img_size))
    elif args.command == 'evaluate':
        from .models.evaluate import evaluate
        result = evaluate(args.checkpoint,args.split_version,args.eval_split,args.rule_version)
    elif args.command == 'predict':
        from .models.predict import predict
        result = predict(args.checkpoint,args.image)
    elif args.command == 'export-yolo':
        from .data.export_yolo import export_yolo_dataset
        result = export_yolo_dataset(args.split_version,args.output,args.limit_per_split,args.copy_images)
    elif args.command == 'import-coco-drone':
        from .data.import_coco_drone import convert_coco_to_yolo
        result = convert_coco_to_yolo(args.coco_json,args.frames_root,args.output,args.split_name,args.limit)
    elif args.command == 'train-hybrid':
        from .models.hybrid_image import train_hybrid_classifier
        result = train_hybrid_classifier(args.split_version,args.rule_version,args.epochs,args.seed,args.run_name)
    elif args.command == 'predict-image':
        from pathlib import Path
        from .models.hybrid_image import analyze_image
        from .vision.detector import VehicleDetector
        target = Path(args.input)
        if target.is_dir():
            detector = VehicleDetector(weights=args.weights, imgsz=args.imgsz)
            paths = sorted(p for p in target.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'})
            out_dir = Path(args.save_vis) if args.save_vis else None
            result = [
                analyze_image(
                    p, weights=args.weights, roi=args.roi, hybrid_checkpoint=args.hybrid_checkpoint,
                    cnn_checkpoint=args.cnn_checkpoint,
                    save_vis=(out_dir / f'{p.stem}_vis.jpg') if out_dir else None,
                    save_db=args.save_db, detector=detector, preset=args.preset, imgsz=args.imgsz,
                )
                for p in paths
            ]
        else:
            result = analyze_image(
                target, weights=args.weights, roi=args.roi, hybrid_checkpoint=args.hybrid_checkpoint,
                cnn_checkpoint=args.cnn_checkpoint,
                save_vis=args.save_vis, save_db=args.save_db, preset=args.preset, imgsz=args.imgsz,
            )
    elif args.command == 'predict-video':
        from .video.pipeline import analyze_video
        result = analyze_video(
            args.input, weights=args.weights, roi=args.roi, target_fps=args.fps,
            save_vis=args.save_vis, tracker=args.tracker, confirm_sec=args.confirm_sec,
            max_seconds=args.max_seconds, preset=args.preset, imgsz=args.imgsz, save_db=args.save_db,
        )
    elif args.command == 'evaluate-video':
        from .video.evaluate_video import evaluate_video
        result = evaluate_video(args.manifest,args.weights,args.roi,args.fps,args.confirm_sec)
    elif args.command == 'evaluate-hybrid':
        from .models.evaluate_hybrid import evaluate_hybrid
        result = evaluate_hybrid(args.split_version,args.hybrid_checkpoint,args.weights,args.eval_split)
    else:
        from .app.server import serve_app
        serve_app(args.port, args.weights, args.hybrid_checkpoint)
        return
    print(json.dumps(result,ensure_ascii=False,indent=2,default=str))


if __name__ == '__main__':
    main()
