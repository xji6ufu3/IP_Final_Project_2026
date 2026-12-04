"""A minimal, portable GUI inspired by last year's coursework viewer.

Student algorithms are run separately; this GUI only loads their saved results.
"""
from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk, scrolledtext
from PIL import Image, ImageTk

from core import (BONES, ViewerError, auto_gt_dir, dice_score, export_dice_csv,
                  get_images, get_mask, get_xray,
                  render_mask_view, same_folder, inspect_all_paths)

BG = '#f4f6f8'
WHITE = '#ffffff'
BORDER = '#d8dfe6'
TEXT = '#253244'
MUTED = '#617083'
RED = '#e63a47'
GREEN = '#20b567'
BLUE = '#2d6aab'


def place_image(canvas: tk.Canvas, image: Image.Image | None, placeholder: str='尚未載入影像'):
    canvas.delete('all')
    w, h = max(25,canvas.winfo_width()), max(25,canvas.winfo_height())
    if image is None:
        canvas.create_text(w/2,h/2,text=placeholder,fill=MUTED,justify='center',font=('Arial',11))
        canvas.photo = None
        return
    preview=image.copy()
    preview.thumbnail((max(1,w-12),max(1,h-12)),Image.Resampling.LANCZOS)
    photo=ImageTk.PhotoImage(preview)
    canvas.create_image(w/2,h/2,image=photo,anchor='center')
    canvas.photo = photo


class XrayViewer(tk.Tk):
    def __init__(self, xray: str='', gt: str='', pred: str=''):
        super().__init__()
        self.title('2026 Wrist X-ray Analysis Viewer - Task 1')
        self.geometry('1200x760')
        self.minsize(990,700)
        self.configure(bg=BG)
        self.images: list[Path] = []
        self.index=0
        self.view_images: dict[str,Image.Image | None] = {}
        self.xray_dir=tk.StringVar(value=xray)
        self.gt_dir=tk.StringVar(value=gt)
        self.pred_dir=tk.StringVar(value=pred)
        self.image_name=tk.StringVar(value='尚未載入')
        self.status=tk.StringVar(value='請先載入 X-ray 資料夾（例如 Public_20）。')
        self.n_images=tk.StringVar(value='— / —')
        self.dice_vars={bone:tk.StringVar(value='N/A') for bone in BONES}
        self.mask_states={bone:tk.StringVar(value='GT: -- | Pred: --') for bone in BONES}
        self.render_after=None
        self._build()
        if xray:
            if not gt:
                detected=auto_gt_dir(xray)
                if detected is not None:
                    self.gt_dir.set(str(detected))
            self.load_xrays()

    def _button(self, parent, label, command, primary=False):
        return tk.Button(parent,text=label,command=command,fg=WHITE if primary else TEXT,
                         bg=BLUE if primary else '#e9eef4',activebackground='#bfd1e6',
                         relief='flat',font=('Arial',10),padx=11,pady=5,cursor='hand2')

    def _field(self, container, row, label, textvar, handler):
        tk.Label(container,text=label,bg=WHITE,fg=TEXT,font=('Arial',10),anchor='w').grid(row=row,column=0,sticky='w',padx=(14,10),pady=5)
        tk.Entry(container,textvariable=textvar,bg=WHITE,fg=TEXT,relief='solid',bd=1,
                 highlightbackground=BORDER,font=('Arial',10)).grid(row=row,column=1,sticky='ew',pady=5,ipady=4)
        self._button(container,'選擇資料夾',handler).grid(row=row,column=2,padx=(9,14),pady=4)

    def _build(self):
        heading=tk.Frame(self,bg=WHITE)
        heading.pack(fill='x')
        tk.Label(heading,text='Wrist X-ray Analysis Viewer — Task 1',font=('Arial',19,'bold'),fg=TEXT,bg=WHITE).pack(side='left',padx=21,pady=(12,10))
        tk.Label(heading,text='Bone Segmentation & Dice Evaluation  |  2026',font=('Arial',10),fg=MUTED,bg=WHITE).pack(side='left',pady=(18,10))
        tk.Frame(self,bg='#be2d30',height=3).pack(fill='x')

        paths=tk.Frame(self,bg=WHITE,highlightbackground=BORDER,highlightthickness=1)
        paths.pack(fill='x',padx=16,pady=(11,7))
        paths.grid_columnconfigure(1,weight=1)
        self._field(paths,0,'X-ray 影像',self.xray_dir,self.select_xray)
        self._field(paths,1,'GT Masks',self.gt_dir,self.select_gt)
        self._field(paths,2,'學生預測結果',self.pred_dir,self.select_pred)

        nav=tk.Frame(self,bg=BG)
        nav.pack(fill='x',padx=18,pady=(2,9))
        self._button(nav,'◀ 上一張',lambda:self.change(-1)).pack(side='left')
        self._button(nav,'下一張 ▶',lambda:self.change(1)).pack(side='left',padx=(7,13))
        tk.Label(nav,text='目前影像：',bg=BG,fg=TEXT,font=('Arial',10)).pack(side='left')
        self.selector=ttk.Combobox(nav,textvariable=self.image_name,values=[],state='readonly',width=16)
        self.selector.pack(side='left')
        self.selector.bind('<<ComboboxSelected>>',self.jump)
        tk.Label(nav,textvariable=self.n_images,bg=BG,fg=MUTED,font=('Arial',10)).pack(side='left',padx=(12,0))
        self._button(nav,'重新整理',self.refresh,True).pack(side='right',padx=(8,0))
        self._button(nav,'匯出 Dice CSV',self.save_csv).pack(side='right')
        self._button(nav,'\u6aa2\u67e5\u8def\u5f91',self.check_paths).pack(side='right',padx=(0,8))
        self._button(nav,'\u6e05\u9664\u9810\u6e2c',self.clear_prediction).pack(side='right',padx=(0,8))

        main=tk.Frame(self,bg=BG)
        main.pack(fill='both',expand=True,padx=16,pady=(0,9))
        main.grid_columnconfigure(0,weight=3,uniform='main')
        main.grid_columnconfigure(1,weight=7,uniform='main')
        main.grid_rowconfigure(0,weight=1)

        left=tk.Frame(main,bg=WHITE,highlightbackground=BORDER,highlightthickness=1)
        left.grid(row=0,column=0,sticky='nsew',padx=(0,11))
        tk.Label(left,text='Original X-ray',bg=WHITE,fg=TEXT,
                 font=('Arial',12,'bold')).pack(anchor='w',padx=12,pady=(10,5))
        self.left_canvases={}
        canvas=tk.Canvas(left,bg='#20232b',highlightthickness=0)
        canvas.pack(fill='both',expand=True,padx=13,pady=(4,13))
        canvas.bind('<Configure>',lambda e:self._draw_one('original'))
        self.left_canvases['original']=canvas

        right=tk.Frame(main,bg=WHITE,highlightbackground=BORDER,highlightthickness=1)
        right.grid(row=0,column=1,sticky='nsew')
        top=tk.Frame(right,bg=WHITE)
        top.pack(fill='x',padx=12,pady=(9,6))
        tk.Label(top,text='Task 1 — Bone Segmentation',bg=WHITE,fg=TEXT,
                 font=('Arial',12,'bold')).pack(side='left')
        tk.Label(top,text='綠色：GT    紅色：Prediction',bg=WHITE,fg=MUTED,
                 font=('Arial',10)).pack(side='right')

        columns=tk.Frame(right,bg=WHITE)
        columns.pack(fill='both',expand=True,padx=9)
        self.bone_canvases={}
        for i,(bone,short,zh) in enumerate([('Capitate','C','頭狀骨'),('Scaphoid','S','舟狀骨'),('Lunate','L','月狀骨')]):
            columns.grid_columnconfigure(i,weight=1,uniform='bone')
            block=tk.Frame(columns,bg=WHITE,highlightbackground=BORDER,highlightthickness=1)
            block.grid(row=0,column=i,sticky='nsew',padx=4,pady=4)
            tk.Label(block,text=f'{short} · {bone}（{zh}）',bg=WHITE,fg=TEXT,font=('Arial',10,'bold')).pack(pady=(9,5))
            canvas=tk.Canvas(block,bg='#20232b',highlightthickness=0,height=268)
            canvas.pack(fill='both',expand=True,padx=6,pady=(0,6))
            canvas.bind('<Configure>',lambda e,k=bone:self._draw_one(k))
            self.bone_canvases[bone]=canvas
            tk.Label(block,textvariable=self.mask_states[bone],bg=WHITE,fg=MUTED,font=('Arial',9)).pack(anchor='w',padx=9,pady=(0,3))
            line=tk.Frame(block,bg=WHITE)
            line.pack(fill='x',padx=9,pady=(1,11))
            tk.Label(line,text='Dice coefficient',bg=WHITE,fg=MUTED,font=('Arial',9)).pack(side='left')
            tk.Label(line,textvariable=self.dice_vars[bone],bg=WHITE,fg=BLUE,font=('Arial',12,'bold')).pack(side='right')
        columns.grid_rowconfigure(0,weight=1)


        footer=tk.Frame(self,bg=BG)
        footer.pack(fill='x',padx=18,pady=(0,9))
        tk.Label(footer,textvariable=self.status,bg=BG,fg=MUTED,font=('Arial',9),anchor='w').pack(side='left',fill='x',expand=True)
        tk.Label(footer,text='GUI 僅讀取結果，不執行學生演算法',bg=BG,fg=MUTED,font=('Arial',9)).pack(side='right')

    def _browse(self, var: tk.StringVar):
        path=filedialog.askdirectory(title='選擇資料夾')
        if path:
            var.set(path)
            return True
        return False

    def select_xray(self):
        old_xray=self.xray_dir.get()
        if self._browse(self.xray_dir):
            if self.xray_dir.get() != old_xray:
                # IDs can repeat across Public and Demo; avoid stale prediction/GT paths.
                self.gt_dir.set('')
                self.pred_dir.set('')
            detected=auto_gt_dir(self.xray_dir.get())
            if detected is not None:
                self.gt_dir.set(str(detected))
            self.load_xrays()

    def select_gt(self):
        if self._browse(self.gt_dir):
            self.refresh()

    def select_pred(self):
        if self._browse(self.pred_dir):
            self.refresh()

    def clear_prediction(self):
        self.pred_dir.set('')
        self.refresh()

    def check_paths(self):
        report = inspect_all_paths(self.images, self.gt_dir.get().strip() or None,
                                   self.pred_dir.get().strip() or None)
        top = tk.Toplevel(self)
        top.title('Check X-ray / Mask Folders')
        top.geometry('930x610')
        text = scrolledtext.ScrolledText(top, wrap='word',font=('Courier',11),padx=12,pady=10)
        text.pack(fill='both',expand=True)
        text.insert('1.0',report)
        text.configure(state='disabled')
        top.transient(self)
        top.lift()

    def load_xrays(self):
        try:
            images=get_images(self.xray_dir.get())
        except (ViewerError, OSError) as err:
            self.status.set(str(err))
            messagebox.showerror('載入失敗',str(err))
            return
        self.images=images
        self.index=0
        names=[p.name for p in self.images]
        self.selector['values']=names
        self.n_images.set(f'1 / {len(images)}')
        self.refresh()

    def change(self, offset: int):
        if not self.images: return
        self.index=(self.index+offset)%len(self.images)
        self.refresh()

    def jump(self, _event=None):
        selected=self.image_name.get()
        for i,p in enumerate(self.images):
            if p.name==selected:
                self.index=i
                self.refresh()
                return

    def refresh(self):
        if not self.images:
            self.view_images={}
            self._draw_all()
            return
        p=self.images[self.index]
        self.image_name.set(p.name)
        self.n_images.set(f'{self.index+1} / {len(self.images)}')
        try:
            gray=get_xray(p)
        except ViewerError as err:
            self.status.set(str(err)); return
        self.view_images={'original':Image.fromarray(gray).convert('RGB')}
        gt_root=self.gt_dir.get().strip() or None
        pred_root=self.pred_dir.get().strip() or None
        if same_folder(gt_root, pred_root):
            self.pred_dir.set('')
            pred_root=None
            messagebox.showwarning('GT / Prediction 路徑重複',
                'GT Masks 與學生預測結果選到了同一個資料夾。\n'
                '為防止將 Ground Truth 當作預測，已清空學生預測結果。\n'
                '尚未有學生預測時，可只載入 GT 顯示綠色輪廓。')
        problems=[]
        for bone in BONES:
            gt,gt_status=get_mask(gt_root,bone,p.stem,gray.shape)
            pred,pred_status=get_mask(pred_root,bone,p.stem,gray.shape)
            self.mask_states[bone].set(f'GT: {"OK" if gt_status=="OK" else "Missing/Invalid"}  |  Pred: {"OK" if pred_status=="OK" else "N/A"}')
            if gt_root and gt_status != 'OK': problems.append(f'GT {bone}: {gt_status}')
            if pred_root and pred_status != 'OK': problems.append(f'Pred {bone}: {pred_status}')
            self.view_images[bone]=render_mask_view(gray,gt,pred)
            self.dice_vars[bone].set(f'{dice_score(pred,gt):.4f}' if gt is not None and pred is not None else 'N/A')
        has_all = all(self.dice_vars[b].get() != 'N/A' for b in BONES)
        state = ('完整載入 GT / Prediction，Dice 已更新' if has_all else '影像已載入；GT 或 Prediction 尚未齊全，Dice 顯示 N/A')
        if problems:
            state = '；'.join(problems[:2]) + ('…' if len(problems)>2 else '')
        self.status.set(f'{p.name}  |  {len(self.images)} 張影像  |  {state}')
        self._draw_all()

    def _draw_one(self,key: str):
        canvas = self.left_canvases.get(key) if key in self.left_canvases else self.bone_canvases.get(key)
        if canvas:
            msg='尚未載入 X-ray'
            place_image(canvas,self.view_images.get(key),msg)

    def _draw_all(self):
        for key in ('original',)+BONES:
            self._draw_one(key)

    def save_csv(self):
        if not self.images:
            messagebox.showwarning('無法匯出','請先載入 X-ray 資料。')
            return
        filename=filedialog.asksaveasfilename(title='儲存 Dice CSV',defaultextension='.csv',filetypes=[('CSV','*.csv')],initialfile='task1_dice_scores.csv')
        if not filename: return
        if same_folder(self.gt_dir.get().strip(),self.pred_dir.get().strip()):
            messagebox.showerror('無法評分','GT 路徑與 Prediction 路徑相同，請先清除或更正 Prediction。')
            return
        try:
            n_dice=export_dice_csv(filename,self.images,self.gt_dir.get().strip() or None,self.pred_dir.get().strip() or None)
        except (OSError, ViewerError) as err:
            messagebox.showerror('匯出失敗',str(err)); return
        messagebox.showinfo('匯出完成',f'已儲存：{filename}\n完整 Dice：{n_dice}/{len(self.images)} 張')


def main():
    parser=argparse.ArgumentParser(description='Wrist X-ray Task 1 bone segmentation / Dice viewer')
    parser.add_argument('--xrays',default='',help='Public_20 or images folder')
    parser.add_argument('--gt',default='',help='GT folder with Capitate/, Scaphoid/, Lunate/')
    parser.add_argument('--pred',default='',help='Student_Output folder')
    args=parser.parse_args()
    app=XrayViewer(args.xrays,args.gt,args.pred)
    app.mainloop()

if __name__=='__main__':
    main()
