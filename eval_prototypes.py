# Đo độ chính xác nhận diện loài mới bằng nguyên mẫu, KHÔNG train.
# Dữ liệu: thư mục gồm các thư mục con, mỗi thư mục = 1 loài MÀ MODEL CHƯA HỌC (tên thư mục = nhãn):
#   D:\DATN\new_species\Alocasia_zebrina\*.jpg ...
# Cách đo: mỗi loài lấy ngẫu nhiên K ảnh làm mẫu, phần còn lại để thử. Ngoài ra (tuỳ chọn) thư mục ảnh các loài
# model ĐÃ biết (--known) để đo tỉ lệ "nhận nhầm thành loài mới".
# Chạy: .venv\Scripts\python eval_prototypes.py D:\DATN\new_species --shots 5 [--known D:\DATN\known_samples]
import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.argv_backup = list(sys.argv)
sys.argv = sys.argv[:1]          # main.py không đọc argv khi import, nhưng giữ an toàn
import main  # noqa: E402  (nạp model như server)
import prototypes as proto  # noqa: E402
sys.argv = sys.argv_backup

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXT)


def main_() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("new_dir", type=Path)
    ap.add_argument("--known", type=Path, help="ảnh các loài model đã biết (thư mục con = nhãn của model)")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    predictor = main.HouseplantPredictor.load()

    def feat(p: Path) -> np.ndarray:
        return predictor.embed(main.decode_image(p.read_bytes()))[0].cpu().numpy()

    def head_probs(f: np.ndarray) -> np.ndarray:
        import torch
        with torch.inference_mode():
            return torch.softmax(predictor.head(torch.from_numpy(f[None]).to(predictor.device)), 1)[0].cpu().numpy()

    store = proto.PrototypeStore(Path(main.WORKSPACE_DIR / ".tmp" / "eval_prototypes"))
    for l in list(store.labels):
        store.remove(l)

    tests: list[tuple[str, np.ndarray]] = []
    for d in sorted(p for p in args.new_dir.iterdir() if p.is_dir()):
        imgs = images_in(d)
        if len(imgs) <= args.shots:
            print(f"bỏ qua {d.name}: chỉ {len(imgs)} ảnh")
            continue
        random.shuffle(imgs)
        shots, rest = imgs[:args.shots], imgs[args.shots:]
        emb = []
        for p in shots:
            img = main.decode_image(p.read_bytes())
            emb += [predictor.embed(img)[0].cpu().numpy(), predictor.embed(img, flip=True)[0].cpu().numpy()]
        info = store.enroll(d.name, np.stack(emb))
        print(f"+ {d.name}: {len(shots)} mẫu, cohesion {info['cohesion']}, thử {len(rest)} ảnh")
        tests += [(d.name, feat(p)) for p in rest]

    known: list[tuple[str, np.ndarray]] = []
    if args.known:
        for d in sorted(p for p in args.known.iterdir() if p.is_dir()):
            known += [(d.name, feat(p)) for p in images_in(d)]

    sims_pos, sims_neg = [], []
    top1 = top3 = 0
    for label, f in tests:
        m = store.match(f)
        sims_pos.append(next(s for l, s, _ in m if l == label))
        sims_neg += [s for l, s, _ in m if l != label]
        ranked = proto.merge(head_probs(f), predictor.labels, m, 3)
        top1 += ranked[0][0] == label
        top3 += label in [r[0] for r in ranked]
    false_new = 0
    for label, f in known:
        m = store.match(f)
        sims_neg.append(m[0][1])
        false_new += proto.merge(head_probs(f), predictor.labels, m, 1)[0][2] == "prototype"

    n = max(len(tests), 1)
    print("\n===== KẾT QUẢ =====")
    print(f"Ngưỡng hiện tại PROTO_MIN_SIM={proto.MIN_SIM}, PROTO_TEMP={proto.TEMPERATURE}")
    print(f"Loài mới: top-1 {top1 / n * 100:.1f}% | top-3 {top3 / n * 100:.1f}% ({len(tests)} ảnh)")
    if known:
        print(f"Loài cũ bị nhận nhầm thành loài mới: {false_new / len(known) * 100:.1f}% ({len(known)} ảnh)")
    if sims_pos and sims_neg:
        pos, neg = np.array(sims_pos), np.array(sims_neg)
        print(f"Cosine đúng loài: trung vị {np.median(pos):.3f} (p10 {np.percentile(pos, 10):.3f})")
        print(f"Cosine sai loài : trung vị {np.median(neg):.3f} (p95 {np.percentile(neg, 95):.3f})")
        best = max(np.arange(0.3, 0.9, 0.01), key=lambda t: (pos >= t).mean() + (neg < t).mean())
        print(f"Gợi ý PROTO_MIN_SIM ≈ {best:.2f} (cân bằng nhận đúng / nhận nhầm)")


if __name__ == "__main__":
    main_()
