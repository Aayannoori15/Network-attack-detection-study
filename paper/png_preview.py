"""Render PNG previews from the current make_figs.py (PDFs are what ship)."""
src = open("paper/make_figs.py").read()
src = src.replace('fig.savefig(f"{FIGS}/fig_', 'fig.savefig(f"{FIGS}/png_fig_')
src = src.replace('.pdf")', '.png", dpi=170)')
exec(compile(src, "make_figs(png)", "exec"))
