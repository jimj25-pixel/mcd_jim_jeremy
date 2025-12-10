import tkinter as tk
from tkinter import filedialog, messagebox, Label, Frame, Button
from PIL import Image, ImageTk
import cv2
import numpy as np
import os
from sklearn.tree import DecisionTreeClassifier

class BotolClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Deteksi Botol Kecap vs Sambal")
        self.root.geometry("700x600")
        self.root.configure(bg="#f0f0f0")

        # Variabel Data
        self.train_data = []
        self.train_labels = []
        self.model = None
        self.is_trained = False
        self.kecap_dir = ""
        self.sambal_dir = ""

        # --- UI Layout ---
        
        # Header
        lbl_title = tk.Label(root, text="Klasifikasi Botol (HSV & Aspect Ratio)", font=("Arial", 16, "bold"), bg="#f0f0f0")
        lbl_title.pack(pady=10)

        # Frame Training
        frame_train = tk.LabelFrame(root, text="1. Training Data", padx=10, pady=10, bg="#f0f0f0")
        frame_train.pack(fill="x", padx=20, pady=5)

        self.btn_kecap = tk.Button(frame_train, text="Pilih Folder 'Botol Kecap'", command=self.load_kecap_dir, width=25)
        self.btn_kecap.grid(row=0, column=0, padx=5, pady=5)
        self.lbl_kecap_status = tk.Label(frame_train, text="Belum dipilih", fg="red", bg="#f0f0f0")
        self.lbl_kecap_status.grid(row=0, column=1, padx=5)

        self.btn_sambal = tk.Button(frame_train, text="Pilih Folder 'Botol Sambal'", command=self.load_sambal_dir, width=25)
        self.btn_sambal.grid(row=1, column=0, padx=5, pady=5)
        self.lbl_sambal_status = tk.Label(frame_train, text="Belum dipilih", fg="red", bg="#f0f0f0")
        self.lbl_sambal_status.grid(row=1, column=1, padx=5)

        self.btn_train = tk.Button(frame_train, text="Latih Model (Decision Tree)", command=self.train_model, bg="#4CAF50", fg="white", font=("Arial", 10, "bold"))
        self.btn_train.grid(row=2, column=0, columnspan=2, pady=10, sticky="ew")

        # Frame Testing
        frame_test = tk.LabelFrame(root, text="2. Testing / Deteksi", padx=10, pady=10, bg="#f0f0f0")
        frame_test.pack(fill="both", expand=True, padx=20, pady=5)

        self.btn_upload = tk.Button(frame_test, text="Upload Gambar Test", command=self.upload_test_image, width=20)
        self.btn_upload.pack(pady=5)

        # Canvas untuk menampilkan gambar
        self.canvas_img = tk.Label(frame_test, text="Gambar akan muncul di sini", bg="#ddd", width=400, height=300)
        self.canvas_img.pack(pady=10)

        # Label Hasil
        self.lbl_result = tk.Label(frame_test, text="Hasil Prediksi: -", font=("Arial", 14, "bold"), bg="#f0f0f0", fg="#333")
        self.lbl_result.pack(pady=10)

        # Label Fitur Info
        self.lbl_info = tk.Label(frame_test, text="", font=("Arial", 9), bg="#f0f0f0", fg="#555")
        self.lbl_info.pack(pady=5)

    def extract_features(self, image_path):
        """
        Mengekstrak fitur: Rata-rata HSV dan Rasio Aspek
        """
        try:
            img = cv2.imread(image_path)
            if img is None:
                return None
            
            # Resize untuk konsistensi dan kecepatan
            img = cv2.resize(img, (200, 200))
            
            # 1. Konversi ke HSV
            hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            
            # 2. Masking sederhana untuk memisahkan objek dari background
            # Kita asumsikan background cenderung terang/putih atau sangat gelap, 
            # jadi kita ambil pixel yang saturasinya cukup atau value-nya tidak ekstrem.
            # Namun, untuk simplifikasi kita ambil rata-rata pixel di tengah gambar (center crop)
            h, w, _ = hsv_img.shape
            center_h, center_w = h // 2, w // 2
            crop_size = 60
            center_crop = hsv_img[center_h-crop_size:center_h+crop_size, center_w-crop_size:center_w+crop_size]
            
            # Rata-rata warna HSV (Mean Hue, Mean Saturation, Mean Value)
            avg_hsv = np.mean(center_crop, axis=(0, 1))
            mean_h, mean_s, mean_v = avg_hsv[0], avg_hsv[1], avg_hsv[2]

            # 3. Hitung Rasio Aspek (Tinggi / Lebar) menggunakan Contours
            # Ubah ke Grayscale & Threshold
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV) # Asumsi objek lebih gelap dari bg
            
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            aspect_ratio = 1.0
            if contours:
                # Ambil kontur terbesar
                c = max(contours, key=cv2.contourArea)
                x, y, cw, ch = cv2.boundingRect(c)
                if cw > 0:
                    aspect_ratio = float(ch) / cw
            
            # Fitur yang dikembalikan: [Hue, Saturation, Value, AspectRatio]
            return [mean_h, mean_s, mean_v, aspect_ratio]

        except Exception as e:
            print(f"Error extracting features: {e}")
            return None

    def load_kecap_dir(self):
        dir_path = filedialog.askdirectory(title="Pilih Folder Gambar Botol Kecap")
        if dir_path:
            self.kecap_dir = dir_path
            self.lbl_kecap_status.config(text=f"Terpilih: {os.path.basename(dir_path)}", fg="green")

    def load_sambal_dir(self):
        dir_path = filedialog.askdirectory(title="Pilih Folder Gambar Botol Sambal")
        if dir_path:
            self.sambal_dir = dir_path
            self.lbl_sambal_status.config(text=f"Terpilih: {os.path.basename(dir_path)}", fg="green")

    def train_model(self):
        if not self.kecap_dir or not self.sambal_dir:
            messagebox.showwarning("Peringatan", "Harap pilih kedua folder data latih terlebih dahulu.")
            return

        self.train_data = []
        self.train_labels = []

        # Label 0: Kecap, Label 1: Sambal
        
        # Proses Folder Kecap
        count_kecap = 0
        for fname in os.listdir(self.kecap_dir):
            path = os.path.join(self.kecap_dir, fname)
            feat = self.extract_features(path)
            if feat is not None:
                self.train_data.append(feat)
                self.train_labels.append(0) # 0 = Kecap
                count_kecap += 1

        # Proses Folder Sambal
        count_sambal = 0
        for fname in os.listdir(self.sambal_dir):
            path = os.path.join(self.sambal_dir, fname)
            feat = self.extract_features(path)
            if feat is not None:
                self.train_data.append(feat)
                self.train_labels.append(1) # 1 = Sambal
                count_sambal += 1

        if len(self.train_data) == 0:
            messagebox.showerror("Error", "Tidak ada gambar valid ditemukan.")
            return

        # =================================================================
        # 1. Lakukan DATA SPLITTING (Misalnya 80% Training, 20% Testing)
        # =================================================================
        X = np.array(self.train_data)
        y = np.array(self.train_labels)

        # Import yang diperlukan di awal file: from sklearn.model_selection import train_test_split
        from sklearn.model_selection import train_test_split
        
        # Pisahkan menjadi Training dan Testing set
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # =================================================================
        # 2. Training Decision Tree HANYA pada X_train dan y_train
        # =================================================================
        from sklearn.tree import DecisionTreeClassifier
        self.model = DecisionTreeClassifier(random_state=42) # Inisialisasi model
        self.model.fit(self.X_train, self.y_train) # Latih model

        # =================================================================
        # 3. Evaluasi pada Data Testing (Untuk data Laporan Bab IV)
        # =================================================================
        from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
        
        # Prediksi menggunakan data test
        self.y_pred = self.model.predict(self.X_test)
        
        # Hitung Metrik
        accuracy = accuracy_score(self.y_test, self.y_pred)
        self.conf_matrix = confusion_matrix(self.y_test, self.y_pred)
        self.report = classification_report(self.y_test, self.y_pred, output_dict=True, zero_division=0)


        # Update Pesan Sukses
        msg = (
            f"Training Selesai! (80/20 Split)\n"
            f"Data Training: {len(self.X_train)} item\n"
            f"Data Testing: {len(self.X_test)} item\n"
            f"Akurasi Test: {accuracy*100:.2f}%"
        )
        self.is_trained = True
        messagebox.showinfo("Sukses", msg)

    def upload_test_image(self):
        if not self.is_trained:
            messagebox.showwarning("Peringatan", "Model belum dilatih. Silakan lakukan training terlebih dahulu.")
            return

        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if not file_path:
            return

        # Tampilkan Gambar di GUI
        img_open = Image.open(file_path)
        img_open = img_open.resize((300, 300)) # Resize untuk display
        img_tk = ImageTk.PhotoImage(img_open)
        self.canvas_img.config(image=img_tk, width=300, height=300, text="")
        self.canvas_img.image = img_tk

        # Ekstraksi Fitur & Prediksi
        features = self.extract_features(file_path)
        
        if features:
            prediction = self.model.predict([features])[0]
            
            if prediction == 0:
                hasil_text = "Botol KECAP"
                color = "black" # Kecap identik hitam
            else:
                hasil_text = "Botol SAMBAL"
                color = "red"   # Sambal identik merah

            self.lbl_result.config(text=f"Prediksi: {hasil_text}", fg=color)
            
            # Tampilkan info fitur untuk debug/verifikasi
            info_text = (f"Rata-rata HSV: H={features[0]:.1f}, S={features[1]:.1f}, V={features[2]:.1f}\n"
                         f"Rasio Aspek (H/W): {features[3]:.2f}")
            self.lbl_info.config(text=info_text)
        else:
            self.lbl_result.config(text="Gagal memproses gambar", fg="gray")

if __name__ == "__main__":
    root = tk.Tk()
    app = BotolClassifierApp(root)
    root.mainloop()