# Praktikum Kecerdasan Buatan - JARINGAN SYARAF TIRUAN (JST)

Repositori ini berisi implementasi algoritma Jaringan Saraf Tiruan (JST) yang dikerjakan pada Praktikum Kecerdasan Buatan. Program ini bertujuan untuk klasifikasi data gambar tangan (rock, paper, scissors) menggunakan TensorFlow dan Keras. Program ini menggunakan Convolutional Neural Network (CNN) untuk klasifikasi gambar.

## Struktur Direktori
- `rockpaperscissor` : Dataset gambar tangan yang digunakan
    - `/paper` : Dataset gambar tangan kertas
    - `/rock` : Dataset gambar tangan batu
    - `/scissors` : Dataset gambar tangan gunting
- `main.py` : File program utama yang berisi implementasi algoritma JST

## Hasil
![image](/img/accuration_loss.png)

Berdasarkan grafik tersebut, dapat disimpulkan bahwa model mengalami peningkatan performa yang sangat baik, ditandai dengan nilai accuracy dan validation accuracy yang mendekati 100% serta loss yang terus menurun hingga hampir nol. Perbedaan antara training dan validation juga kecil, sehingga model terlihat stabil dan tidak mengalami overfitting yang berarti.

## Cara Menjalankan Program
1. Clone Repositori

```bash
git clone https://github.com/kmuiii/H1D024053-PraktikumKB-Pertemuan8.git
```
2. Install Library yang Dibutuhkan

```bash
pip install tensorflow numpy pandas matplotlib
```
3. Jalankan Program

```bash
python main.py
```