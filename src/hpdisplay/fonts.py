"""Fonts used in the project."""
import matplotlib
import matplotlib.font_manager as fm


def format_matplotlib_to_mnras(font_size: int = 20) -> None:
    """Define fonts style for matplotlib.

    Parameters
    ----------
    font_size
        Size of the font. Default = 20.
    """
    font_dirs = ['./fonts', ]
    font_files = fm.findSystemFonts(fontpaths=font_dirs)

    for f in font_files:
        fm.fontManager.addfont(f)

    font = {'family': 'Nimbus Roman No9 L',
            # 'weight' : 'bold',
            'size': font_size}

    matplotlib.rc('font', **font)
    matplotlib.rc('text', usetex=True)
    matplotlib.rc('text.latex', preamble=r'\usepackage{amssymb}')
