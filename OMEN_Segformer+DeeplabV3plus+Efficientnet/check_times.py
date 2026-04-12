import os
from datetime import datetime

ckpt = "checkpoints"
print("=== CHECKPOINT FILE TIMESTAMPS (Modified Time) ===")
for f in sorted(os.listdir(ckpt)):
    p = os.path.join(ckpt, f)
    mt = datetime.fromtimestamp(os.path.getmtime(p))
    ct = datetime.fromtimestamp(os.path.getctime(p))
    print(f"  {mt.strftime('%Y-%m-%d %H:%M:%S')}  (created {ct.strftime('%H:%M:%S')})  {f}")

print()

# Root level model files
for f in ["segformer_efficientnet_b0.pth", "deeplabv3plus.pth"]:
    if os.path.exists(f):
        mt = datetime.fromtimestamp(os.path.getmtime(f))
        ct = datetime.fromtimestamp(os.path.getctime(f))
        print(f"  {mt.strftime('%Y-%m-%d %H:%M:%S')}  (created {ct.strftime('%H:%M:%S')})  {f}")

print()
print("=== TRAINING TIME CALCULATIONS ===")

# Phase 1: Original train.py (epochs 1-5)
ep1 = os.path.join(ckpt, "segformer_efficientnet_b0_epoch_001.pth")
ep5 = os.path.join(ckpt, "segformer_efficientnet_b0_epoch_005.pth")
if os.path.exists(ep1) and os.path.exists(ep5):
    t1 = datetime.fromtimestamp(os.path.getctime(ep1))
    t5 = datetime.fromtimestamp(os.path.getmtime(ep5))
    delta = t5 - t1
    print(f"Phase 1 (train.py, Segformer, 5 epochs):")
    print(f"  Start: {t1.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  End:   {t5.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Duration: {delta}")
    print(f"  Per epoch: {delta.total_seconds()/5:.0f}s ({delta.total_seconds()/5/60:.1f} min)")

# Phase 2: train_resume.py (epochs 6-14)
ep6 = os.path.join(ckpt, "segformer_efficientnet_b0_epoch_006.pth")
ep14 = os.path.join(ckpt, "segformer_efficientnet_b0_epoch_014.pth")
if os.path.exists(ep6) and os.path.exists(ep14):
    t6 = datetime.fromtimestamp(os.path.getctime(ep6))
    t14 = datetime.fromtimestamp(os.path.getmtime(ep14))
    delta = t14 - t6
    print(f"\nPhase 2 (train_resume.py, Segformer, epochs 6-14):")
    print(f"  Start: {t6.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  End:   {t14.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Duration: {delta}")
    print(f"  Per epoch: {delta.total_seconds()/9:.0f}s ({delta.total_seconds()/9/60:.1f} min)")

# Phase 3: train_best.py (DeepLabV3Plus, 50 epochs)
best_csv = os.path.join(ckpt, "training_metrics_best.csv")
best_model = os.path.join(ckpt, "best_model.pth")
last_model = os.path.join(ckpt, "last_epoch.pth")
if os.path.exists(best_csv) and os.path.exists(last_model):
    csv_create = datetime.fromtimestamp(os.path.getctime(best_csv))
    last_mod = datetime.fromtimestamp(os.path.getmtime(last_model))
    delta = last_mod - csv_create
    print(f"\nPhase 3 (train_best.py, DeepLabV3Plus+ResNet50, 50 epochs):")
    print(f"  Start: {csv_create.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  End:   {last_mod.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Duration: {delta}")
    print(f"  Per epoch: {delta.total_seconds()/50:.0f}s ({delta.total_seconds()/50/60:.1f} min)")
    hours = delta.total_seconds() / 3600
    print(f"  Total: {hours:.1f} hours ({delta.total_seconds()/60:.0f} minutes)")

# Total across all phases
if os.path.exists(ep1) and os.path.exists(last_model):
    total_start = datetime.fromtimestamp(os.path.getctime(ep1))
    total_end = datetime.fromtimestamp(os.path.getmtime(last_model))
    total = total_end - total_start
    print(f"\n=== TOTAL TRAINING TIME (all phases) ===")
    print(f"  Start: {total_start.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  End:   {total_end.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Total: {total}")
    print(f"  Total hours: {total.total_seconds()/3600:.1f}")
