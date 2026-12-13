"""Small contextual help popovers for the desktop viewer."""

import tkinter as tk
from tkinter import ttk


class InfoTip:
    """Hover/focus to preview, click to keep open, Escape or focus away to close."""

    _active = None

    def __init__(self, parent, text):
        self.text = text
        self.popup = None
        self.label = None
        self.pending = None
        self.pinned = False
        self.button = ttk.Button(parent, text='ⓘ', width=2, style='Info.TButton',
                                 command=self.toggle, takefocus=True)
        self.button.bind('<Enter>', self._schedule)
        self.button.bind('<FocusIn>', self._focus)
        self.button.bind('<Leave>', self._leave)
        self.button.bind('<FocusOut>', lambda _: self.hide())
        self.button.bind('<Escape>', lambda _: self.hide())
        self.button.bind('<Destroy>', self._destroy)
        root = self.button.winfo_toplevel()
        if not getattr(root, '_info_escape_bound', False):
            root.bind('<Escape>', lambda _: InfoTip._close_active(), add='+')
            root._info_keyboard_navigation = False
            root.bind('<KeyPress-Tab>', lambda _: setattr(root, '_info_keyboard_navigation', True), add='+')
            root.bind('<ButtonPress>', lambda _: setattr(root, '_info_keyboard_navigation', False), add='+')
            root._info_escape_bound = True

    @classmethod
    def _close_active(cls):
        if cls._active is not None:
            cls._active.hide()

    def _cancel(self):
        if self.pending is not None:
            self.button.after_cancel(self.pending)
            self.pending = None

    def _schedule(self, _=None):
        self._cancel()
        self.pending = self.button.after(350, self.show)

    def _focus(self, _=None):
        self._cancel()
        def preview():
            if self.button.winfo_toplevel()._info_keyboard_navigation:
                self.show()
        self.pending = self.button.after(350, preview)

    def _leave(self, _=None):
        self._cancel()
        if not self.pinned:
            self.pending = self.button.after(180, self.hide)

    def set_text(self, text):
        self.text = text
        if self.label is not None:
            self.label.configure(text=text)

    def toggle(self):
        if self.popup is not None and self.pinned:
            self.hide()
        else:
            self.pinned = True
            self.show()

    def show(self):
        self._cancel()
        if self.popup is not None or not self.button.winfo_exists():
            return
        if InfoTip._active is not None:
            InfoTip._active.hide()
        InfoTip._active = self
        self.popup = tk.Toplevel(self.button)
        self.popup.withdraw()
        self.popup.overrideredirect(True)
        scale = self.button.winfo_fpixels('1i') / 96
        frame = ttk.Frame(self.popup, style='Help.TFrame', padding=1)
        frame.pack(fill='both', expand=True)
        self.label = ttk.Label(frame, text=self.text, justify='left',
                               wraplength=round(400 * scale), padding=round(10 * scale),
                               style='Help.TLabel')
        self.label.pack()
        self.popup.bind('<Enter>', lambda _: self._cancel())
        self.popup.bind('<Leave>', self._leave)
        self.popup.bind('<Escape>', lambda _: self.hide())
        self.popup.update_idletasks()
        width, height = self.popup.winfo_reqwidth(), self.popup.winfo_reqheight()
        screen_width, screen_height = self.button.winfo_screenwidth(), self.button.winfo_screenheight()
        x = min(self.button.winfo_rootx(), screen_width - width - 8)
        y = self.button.winfo_rooty() + self.button.winfo_height() + 6
        if y + height > screen_height - 8:
            y = self.button.winfo_rooty() - height - 6
        self.popup.geometry(f'+{max(0,x)}+{max(0,y)}')
        self.popup.deiconify()
        self.popup.lift()

    def hide(self):
        self._cancel()
        if self.popup is not None:
            self.popup.destroy()
        self.popup = self.label = None
        self.pinned = False
        if InfoTip._active is self:
            InfoTip._active = None

    def _destroy(self, event):
        if event.widget is self.button:
            self.hide()
