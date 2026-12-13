"""League client typography, loaded privately for this app (no font installation)."""

from pathlib import Path
import sys
import warnings


_registered = set()
PALETTE = {'app':'#edf2f7','paper':'#ffffff','ink':'#172c40','muted':'#50667a',
           'navy':'#10283f','gold':'#e1c58b','line':'#c4cfdb','selected':'#dcebf8'}


def enable_high_dpi():
    """Call before Tk creates any windows; avoid Windows bitmap enlargement."""
    if sys.platform != 'win32':
        return
    import ctypes

    user32 = ctypes.WinDLL('user32', use_last_error=True)
    try:
        set_awareness = user32.SetProcessDpiAwarenessContext
        set_awareness.argtypes = [ctypes.c_void_p]
        set_awareness.restype = ctypes.c_int
        set_awareness(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2
        # A host may already have chosen awareness; do not override it.
    except AttributeError:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            user32.SetProcessDPIAware()


def load_fonts(project):
    """Register optional bundled faces with Windows GDI and Matplotlib."""
    from matplotlib import font_manager

    for path in sorted((Path(project) / 'assets/riot/fonts').glob('*.otf')):
        path = path.resolve()
        if path in _registered:
            continue
        try:
            font_manager.fontManager.addfont(str(path))
            if sys.platform == 'win32':
                import ctypes
                add_font = ctypes.windll.gdi32.AddFontResourceExW
                add_font.argtypes = [ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_void_p]
                add_font.restype = ctypes.c_int
                if not add_font(str(path), 0x10, None):  # FR_PRIVATE: this process only
                    raise OSError('Windows could not load the private font')
            _registered.add(path)
        except (OSError, RuntimeError, ValueError) as error:
            warnings.warn(f'Optional UI font {path.name} unavailable: {error}', RuntimeWarning)


def configure_typography(root, project):
    """Return heading/body families and apply them to native controls."""
    from tkinter import font, ttk

    load_fonts(project)
    available = {family.casefold(): family for family in font.families(root)}
    fallback = font.nametofont('TkDefaultFont', root=root).actual('family')
    body = available.get('spiegel semibold',
                         available.get('spiegel', available.get('spiegel regular', fallback)))
    heading = available.get('beaufort for lol', body)
    for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkCaptionFont',
                 'TkSmallCaptionFont', 'TkIconFont', 'TkTooltipFont'):
        font.nametofont(name, root=root).configure(family=body, size=11)
    font.nametofont('TkHeadingFont', root=root).configure(family=heading, weight='bold')
    root.option_add('*TCombobox.font', (body, 11))
    root.option_add('*TCombobox*Listbox.font', (body, 11))
    style = ttk.Style(root)
    style.configure('.', font=(body, 11), foreground='#151a20')
    for name in ('TLabel', 'TButton', 'TCheckbutton', 'TRadiobutton', 'TEntry', 'TCombobox'):
        style.configure(name, font=(body, 11))
    style.configure('TButton', padding=6)
    style.configure('Title.TLabel', font=(heading, 22, 'bold'))
    style.configure('Section.TLabel', font=(heading, 12, 'bold'))
    style.configure('TNotebook.Tab', font=(heading, 11, 'bold'))
    row_height = font.Font(root=root, family=body, size=11).metrics('linespace') + round(10 * root.winfo_fpixels('1i') / 96)
    style.configure('Treeview', font=(body, 11), rowheight=row_height)
    style.configure('Treeview.Heading', font=(heading, 11, 'bold'))
    style.configure('TLabelframe', borderwidth=1, relief='solid', bordercolor='#b8bab8')
    style.configure('TLabelframe.Label', font=(heading, 11, 'bold'))
    style.configure('Info.TButton', font=('Segoe UI Symbol', 11), padding=(2, 0))
    style.configure('Help.TFrame', background='#b49a62')
    style.configure('Help.TLabel', font=(body, 11), background='#fff8e8', foreground='#151a20')
    _configure_palette(root,style,heading,body)
    return heading, body


def _configure_palette(root,style,heading,body):
    p=PALETTE
    root.configure(background=p['app'])
    style.configure('.',background=p['paper'],foreground=p['ink'])
    style.configure('TFrame',background=p['paper'])
    style.configure('TLabel',background=p['paper'],foreground=p['ink'])
    style.configure('App.TFrame',background=p['app'])
    style.configure('TPanedwindow',background=p['app'])
    for name in ('Sash','Horizontal.Sash','Vertical.Sash'):
        style.configure(name,background=p['app'],bordercolor=p['app'],
                        lightcolor=p['app'],darkcolor=p['app'])
    style.configure('Header.TFrame',background=p['navy'])
    style.configure('HeaderTitle.TLabel',background=p['navy'],foreground=p['gold'],font=(heading,24,'bold'))
    style.configure('HeaderMeta.TLabel',background=p['navy'],foreground='#d2dfeb',font=(body,10))
    style.configure('Muted.TLabel',foreground=p['muted'],font=(body,10))
    style.configure('Metric.TLabel',foreground=p['navy'],font=(heading,19,'bold'))
    style.configure('Status.TLabel',background=p['app'],foreground=p['muted'],font=(body,10))
    style.configure('Card.TFrame',background=p['paper'],bordercolor=p['line'],relief='solid',borderwidth=1)
    style.configure('TLabelframe',background=p['paper'],bordercolor=p['line'])
    style.configure('TLabelframe.Label',background=p['paper'],foreground=p['navy'])
    style.configure('TSeparator',background=p['line'])
    style.configure('Treeview',background=p['paper'],fieldbackground=p['paper'],foreground=p['ink'],bordercolor=p['line'])
    style.map('Treeview',background=[('selected',p['selected'])],foreground=[('selected',p['navy'])])
    style.configure('Treeview.Heading',background='#eaf0f6',foreground=p['navy'],padding=(8,6))
    style.configure('TNotebook',background=p['paper'],borderwidth=0)
    style.configure('TNotebook.Tab',background='#eaf0f6',foreground=p['ink'],padding=(10,7))
    style.map('TNotebook.Tab',background=[('selected',p['navy']),('active','#dce7f1')],
              foreground=[('selected',p['paper']),('active',p['navy'])])
    for name in ('TCheckbutton','TRadiobutton'):
        style.configure(name,background=p['paper'],foreground=p['ink'])
        style.map(name,background=[('active',p['paper'])])
    style.configure('TCombobox',fieldbackground=p['paper'],foreground=p['ink'],arrowsize=14,padding=3)
    style.map('TCombobox',fieldbackground=[('readonly',p['paper'])],foreground=[('readonly',p['ink'])])
    style.configure('TButton',background='#eaf0f6',foreground=p['ink'],bordercolor=p['line'])
    style.map('TButton',background=[('active','#dce7f1')])
    style.configure('Info.TButton',background=p['paper'],foreground='#345878',borderwidth=0,relief='flat')
    style.map('Info.TButton',background=[('active','#eaf0f6')])
    style.configure('Header.Info.TButton',background=p['navy'],foreground=p['gold'],borderwidth=0)
    style.map('Header.Info.TButton',background=[('active','#23435c')])


def style_figure(figure, heading, body):
    """Style only this viewer's figure; leave research plot defaults untouched."""
    from matplotlib.text import Text

    for text in figure.findobj(match=Text):
        # GDI uses the legacy family name; Matplotlib resolves the typographic name.
        text.set_fontfamily('Spiegel' if body.casefold().startswith('spiegel') else body)
        text.set_fontweight(550 if body.casefold().startswith('spiegel') else 'medium')
        text.set_fontsize(max(11, text.get_fontsize()))
    for axes in figure.axes:
        axes.title.set_fontfamily(heading)
        axes.title.set_fontweight('bold')
        axes.title.set_color(PALETTE['navy'])
        if axes.get_xlabel() and axes.get_xlabel()!='Map x':
            axes.set_axisbelow(True)
            axes.xaxis.grid(True,color='#e2e8f0',linewidth=.7)
            axes.spines['top'].set_visible(False)
            axes.spines['right'].set_visible(False)
            axes.spines['left'].set_visible(False)
            axes.spines['bottom'].set_color('#a0afbd')
