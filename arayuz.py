import tkinter as tk
from tkinter import filedialog, messagebox
import threading
from tespit import tespit_et

BG      = "#0D0F14"
PANEL   = "#161B24"
BORDER  = "#1F2937"
ACCENT  = "#00E5FF"
ACCENT2 = "#FF4C6A"
TEXT    = "#E8EDF5"
MUTED   = "#4B5563"
SUCCESS = "#00C896"
DANGER  = "#FF4C6A"

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Ses Analiz Dedektörü")
        self.geometry("520x680")
        self.resizable(False, False)
        self.configure(bg=BG)
        self._secilen_dosya = None
        self._stop_animate = True
        self._wave_idx = 0
        self._build_ui()

    def _build_ui(self):
        header = tk.Frame(self, bg=PANEL, height=70)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(
            header, text="🔊  SES ANALİZ DEDEKTÖRÜ",
            bg=PANEL, fg=ACCENT,
            font=("Courier New", 13, "bold"), pady=22
        ).pack()

        tk.Frame(self, bg=ACCENT, height=2).pack(fill="x")

        card = tk.Frame(self, bg=PANEL)
        card.pack(padx=30, pady=30, fill="both", expand=True)

        wave_frame = tk.Frame(card, bg=BORDER, height=120)
        wave_frame.pack(fill="x", padx=20, pady=(20, 0))
        wave_frame.pack_propagate(False)
        self.wave_label = tk.Label(
            wave_frame,
            text="▁ ▃ ▅ ▇ ▅ ▃ ▁  ▁ ▃ ▅ ▇ ▅ ▃ ▁",
            bg=BORDER, fg=MUTED,
            font=("Courier New", 18)
        )
        self.wave_label.place(relx=0.5, rely=0.5, anchor="center")

        self.lbl_dosya = tk.Label(
            card, text="— henüz dosya seçilmedi —",
            bg=PANEL, fg=MUTED,
            font=("Courier New", 10), pady=10
        )
        self.lbl_dosya.pack()

        tk.Button(
            card, text="  📂  DOSYA SEÇ  ",
            command=self._dosya_sec,
            bg=ACCENT, fg="#000000",
            font=("Courier New", 11, "bold"),
            relief="flat", cursor="hand2",
            activebackground="#00B8D9",
            activeforeground="#000000",
            padx=20, pady=12
        ).pack(pady=(10, 6))

        self.btn_analiz = tk.Button(
            card, text="  🔍  ANALİZ ET  ",
            command=self._analiz_baslat,
            bg=BORDER, fg=MUTED,
            font=("Courier New", 11, "bold"),
            relief="flat", cursor="hand2",
            activebackground="#2D3748",
            activeforeground=TEXT,
            padx=20, pady=12,
            state="disabled"
        )
        self.btn_analiz.pack(pady=(0, 20))

        tk.Frame(card, bg=BORDER, height=1).pack(fill="x", padx=20)

        result_frame = tk.Frame(card, bg=PANEL)
        result_frame.pack(fill="x", padx=20, pady=20)

        tk.Label(
            result_frame, text="SONUÇ",
            bg=PANEL, fg=MUTED,
            font=("Courier New", 9, "bold"), pady=4
        ).pack()

        self.lbl_sonuc = tk.Label(
            result_frame, text="—",
            bg=PANEL, fg=TEXT,
            font=("Courier New", 22, "bold"), pady=10
        )
        self.lbl_sonuc.pack()

        self.lbl_guven = tk.Label(
            result_frame, text="",
            bg=PANEL, fg=MUTED,
            font=("Courier New", 12)
        )
        self.lbl_guven.pack()

        self.lbl_aciklama = tk.Label(
            result_frame, text="",
            bg=PANEL, fg=MUTED,
            font=("Courier New", 10), wraplength=400
        )
        self.lbl_aciklama.pack(pady=(4, 0))

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")
        tk.Label(
            self, text="ASVspoof2019 · Siber Güvenlik Projesi",
            bg=BG, fg=MUTED,
            font=("Courier New", 8), pady=10
        ).pack()

    def _dosya_sec(self):
        yol = filedialog.askopenfilename(
            filetypes=[("Ses Dosyaları", "*.flac *.wav *.mp3")]
        )
        if yol:
            self._secilen_dosya = yol
            ad = yol.replace("\\", "/").split("/")[-1]
            self.lbl_dosya.config(text=f"📄  {ad}", fg=TEXT)
            self.wave_label.config(fg=ACCENT)
            self.btn_analiz.config(
                state="normal", bg=ACCENT2, fg="white",
                activebackground="#CC3355"
            )
            self._reset_sonuc()

    def _analiz_baslat(self):
        if not self._secilen_dosya:
            return
        self.btn_analiz.config(state="disabled", text="  ⏳  ANALİZ EDİLİYOR...")
        self.lbl_sonuc.config(text="...", fg=MUTED)
        self.lbl_guven.config(text="")
        self.lbl_aciklama.config(text="")
        self._animate_wave()
        threading.Thread(target=self._analiz_thread, daemon=True).start()

    def _analiz_thread(self):
        try:
            sonuc = tespit_et(self._secilen_dosya)
            self.after(0, lambda: self._goster_sonuc(sonuc))
        except Exception as e:
            self.after(0, lambda: self._goster_hata(str(e)))

    def _goster_sonuc(self, sonuc):
        self._stop_animate = True
        self.btn_analiz.config(state="normal", text="  🔍  ANALİZ ET  ")

        # Güven yüzdesini ayır
        parcalar = sonuc.split("—")
        etiket = parcalar[0].strip()
        guven_yazi = parcalar[1].strip() if len(parcalar) > 1 else ""

        if "SAHTE" in sonuc:
            self.lbl_sonuc.config(text=f"⚠  {etiket}", fg=DANGER)
            self.lbl_guven.config(text=guven_yazi, fg=DANGER)
            self.lbl_aciklama.config(
                text="Bu ses yapay zeka veya sentetik araçla üretilmiş olabilir.",
                fg=DANGER
            )
            self.wave_label.config(fg=DANGER)
        else:
            self.lbl_sonuc.config(text=f"✔  {etiket}", fg=SUCCESS)
            self.lbl_guven.config(text=guven_yazi, fg=SUCCESS)
            self.lbl_aciklama.config(
                text="Bu ses gerçek (bonafide) olarak sınıflandırıldı.",
                fg=SUCCESS
            )
            self.wave_label.config(fg=SUCCESS)

    def _goster_hata(self, mesaj):
        self._stop_animate = True
        self.btn_analiz.config(state="normal", text="  🔍  ANALİZ ET  ")
        messagebox.showerror("Hata", f"Analiz yapılamadı:\n{mesaj}")
        self._reset_sonuc()

    def _reset_sonuc(self):
        self.lbl_sonuc.config(text="—", fg=TEXT)
        self.lbl_guven.config(text="")
        self.lbl_aciklama.config(text="")

    def _animate_wave(self):
        self._stop_animate = False
        frames = [
            "▁ ▃ ▅ ▇ ▅ ▃ ▁  ▁ ▃ ▅ ▇ ▅ ▃ ▁",
            "▃ ▅ ▇ ▅ ▃ ▁ ▃  ▃ ▅ ▇ ▅ ▃ ▁ ▃",
            "▅ ▇ ▅ ▃ ▁ ▃ ▅  ▅ ▇ ▅ ▃ ▁ ▃ ▅",
            "▇ ▅ ▃ ▁ ▃ ▅ ▇  ▇ ▅ ▃ ▁ ▃ ▅ ▇",
        ]
        self._wave_idx = 0

        def step():
            if self._stop_animate:
                return
            self.wave_label.config(
                text=frames[self._wave_idx % len(frames)], fg=ACCENT
            )
            self._wave_idx += 1
            self.after(180, step)

        step()

if __name__ == "__main__":
    app = App()
    app.mainloop()