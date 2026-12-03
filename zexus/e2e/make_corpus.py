"""Synthetic markdown only: emoji, CJK (BMP and Extension B), long lines, a table-heavy sheet."""
import pathlib, random, sys
root = pathlib.Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=True)
rng = random.Random(7)
EMOJI = "😀🎉🚀📊✅🔥💡🧾"
for pad in range(4):  # every parity of the MCP 300-char snippet cut
    for e in EMOJI[:4]:
        line = "zxqterm laporan harian " + "x" * pad + (e + " ") * 40 + e * 120
        (root / f"emoji-{pad}-{ord(e):x}.md").write_text(f"# Laporan emoji {pad}\n\n{line}\n\nCatatan penutup.\n", encoding="utf-8")
for pad in range(2):
    (root / f"cjk-{pad}.md").write_text("# 报告\n\nzxqterm " + "y" * pad + "𠀀𠀁𠀂" * 120 + "中文报告" * 50 + "\n", encoding="utf-8")
words = "penjualan stok gudang cabang laporan target realisasi biaya pendapatan margin".split()
for i in range(20):
    rows = "\n".join(f"| {d:02d} | {rng.choice(words)} | {rng.randint(1000, 999999)} | {rng.randint(1, 99)}% |" for d in range(1, 120))
    prose = " ".join(rng.choice(words) for _ in range(900))
    (root / f"sheet-{i:02d}.md").write_text(f"# Sheet {i}\n\n| tgl | item | nilai | pct |\n|---|---|---|---|\n{rows}\n\n## Ringkasan\n\n{prose}\n", encoding="utf-8")
print(sum(1 for _ in root.glob("*.md")), "files")
