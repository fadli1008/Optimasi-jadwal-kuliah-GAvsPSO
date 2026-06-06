import pandas as pd
import numpy as np
import random
import time
import copy
from datetime import datetime, timedelta

# ==========================================
# 1. KONFIGURASI INPUT & PARAMETER (Bisa Diubah)
# ==========================================
FILE_EXCEL = "3 Sheet Dataset S1 GA dan PSO2.xlsx" 

# Hari disesuaikan hanya Senin sampai Jumat
INPUT_HARI = "Senin, Selasa, Rabu, Kamis, Jumat"

# Slot jam tetap dari 07.30 s.d 17.05 (Interval 35 menit per SKS)
INPUT_JAM = (
    # Sesi Pagi (Berakhir pukul 12.10 untuk Istirahat)
    "07.30, 08.05, 08.40, 09.15, 09.50, 10.25, 11.00, 11.35, "
    # Sesi Siang - Sore (Mulai setelah Istirahat Siang)
    "13.00, 13.35, 14.10, 14.45, 15.20, 15.55, 16.30, 17.05"
)

# Parameter Spesifik PSO
NUM_PARTICLES = 50   # Jumlah Partikel
MAX_ITER = 100       # Maksimal Iterasi
W_INERTIA = 0.5      # Bobot Inersia
C1_COGNITIVE = 1.5   # Bobot Kognitif (P-Best)
C2_SOCIAL = 2.0      # Bobot Sosial (G-Best)

# Proses List Hari dan Jam
HARI_LIST = [x.strip() for x in INPUT_HARI.split(",") if x.strip()]
JAM_LIST = [x.strip() for x in INPUT_JAM.split(",") if x.strip()]
JUMLAH_TIMESLOT = len(HARI_LIST) * len(JAM_LIST)

# ==========================================
# 2. FUNGSI BACKEND & DECODER
# ==========================================
def load_and_prepare_data(file_path):
    df_ajar = pd.read_excel(file_path, sheet_name='Data Bidang Ajar')
    df_kelas = pd.read_excel(file_path, sheet_name='Data Kelas')
    df_ruang = pd.read_excel(file_path, sheet_name='Data Ruang')

    df_kelas['SKS'] = pd.to_numeric(df_kelas['SKS'], errors='coerce').fillna(0).astype(int)
    df_kelas = df_kelas[df_kelas['SKS'] > 0]
    
    ajar_dict = df_ajar.groupby('Kode Mata Kuliah')['Kode Dosen'].apply(list).to_dict()
    kode_to_nama_dosen = dict(zip(df_ajar['Kode Dosen'], df_ajar['Nama Dosen']))
    
    ruangan = df_ruang['Ruang'].tolist()
    ruang_jurusan = df_ruang['Jurusan'].tolist()
    
    jurusan_to_ruang_idx = {}
    for idx, jur in enumerate(ruang_jurusan):
        jur_norm = str(jur).strip().lower()
        if jur_norm not in jurusan_to_ruang_idx:
            jurusan_to_ruang_idx[jur_norm] = []
        jurusan_to_ruang_idx[jur_norm].append(idx)
    
    def proses_sesi(df_target):
        sesi_list = []
        course_dosen_idx = {} 
        for index, row in df_target.iterrows():
            kode_mk = row['Kode Mata Kuliah']
            if kode_mk in ajar_dict and len(ajar_dict[kode_mk]) > 0:
                if kode_mk not in course_dosen_idx:
                    course_dosen_idx[kode_mk] = 0
                dosen_list = ajar_dict[kode_mk]
                dosen_terpilih = dosen_list[course_dosen_idx[kode_mk] % len(dosen_list)]
                course_dosen_idx[kode_mk] += 1
            else:
                dosen_terpilih = f"DUMMY-{kode_mk}"
                
            nama_lengkap_dosen = kode_to_nama_dosen.get(dosen_terpilih, dosen_terpilih)
            jurusan_kelas = str(row['Jurusan']).strip().lower()
            valid_rooms = jurusan_to_ruang_idx.get(jurusan_kelas, list(range(len(ruangan))))
                
            sesi_list.append({
                'id_sesi': index,
                'kode_mk': kode_mk,
                'nama_mk': row['Nama Mata Kuliah'],
                'sks': row['SKS'],
                'dosen': dosen_terpilih,        
                'nama_dosen': nama_lengkap_dosen, 
                'jurusan': row['Jurusan'],
                'valid_rooms': valid_rooms
            })
        return sesi_list

    sesi_kuliah = proses_sesi(df_kelas)
    return sesi_kuliah, ruangan

def decode_jadwal_ke_dataframe(solusi, sesi_kuliah, ruangan, jumlah_timeslot, hari_list, jam_list):
    peta_ruang = {}
    peta_dosen = {}
    jumlah_sesi_per_hari = len(jam_list)
    
    for i, (id_ruang, id_waktu) in enumerate(solusi):
        sks = sesi_kuliah[i]['sks']
        dosen = sesi_kuliah[i]['dosen']
        for j in range(sks):
            w_aktif = id_waktu + j
            if w_aktif < jumlah_timeslot:
                if (id_ruang, w_aktif) not in peta_ruang: peta_ruang[(id_ruang, w_aktif)] = []
                peta_ruang[(id_ruang, w_aktif)].append(i)
                if (dosen, w_aktif) not in peta_dosen: peta_dosen[(dosen, w_aktif)] = []
                peta_dosen[(dosen, w_aktif)].append(i)

    data_jadwal = []
    for i, (id_ruang, id_waktu) in enumerate(solusi):
        sesi = sesi_kuliah[i]
        sks = sesi['sks']
        dosen = sesi['dosen']
        
        bentrok_ruang = False
        bentrok_dosen = False
        for j in range(sks):
            w_aktif = id_waktu + j
            if w_aktif < jumlah_timeslot:
                if len(peta_ruang.get((id_ruang, w_aktif), [])) > 1: bentrok_ruang = True
                if len(peta_dosen.get((dosen, w_aktif), [])) > 1: bentrok_dosen = True
            else:
                bentrok_ruang = True 
                
        if bentrok_ruang and bentrok_dosen: status = "❌ Bentrok Ruang & Dosen"
        elif bentrok_ruang: status = "⚠️ Bentrok Ruang"
        elif bentrok_dosen: status = "⚠️ Bentrok Dosen"
        else: status = "✅ Aman"
        
        hari_idx = id_waktu // jumlah_sesi_per_hari
        sesi_mulai = id_waktu % jumlah_sesi_per_hari
        sesi_selesai = sesi_mulai + sks - 1
        
        nama_hari = hari_list[hari_idx] if hari_idx < len(hari_list) else "Luar Jadwal"
        jam_mulai = jam_list[sesi_mulai] if sesi_mulai < len(jam_list) else "Luar Jam"
        
        if jam_mulai != "Luar Jam":
            try:
                waktu_mulai = datetime.strptime(jam_mulai, "%H.%M")
                durasi_menit = sks * 35  
                waktu_selesai = waktu_mulai + timedelta(minutes=durasi_menit)
                jam_selesai = waktu_selesai.strftime("%H.%M")
            except ValueError:
                jam_selesai = "Format Jam Salah"
        else:
            jam_selesai = "Luar Jam"
        
        data_jadwal.append({
            'Status': status,
            'Kode MK': sesi['kode_mk'],
            'Mata Kuliah': sesi['nama_mk'],
            'SKS': sks,
            'Dosen Pengampu': sesi['nama_dosen'], 
            'Jurusan Pengampu': sesi['jurusan'],
            'Ruang': ruangan[id_ruang],
            'Hari': nama_hari,
            'Jam Mulai': jam_mulai,
            'Jam Selesai': jam_selesai,  
            'Ket. Sesi': f"Sesi {sesi_mulai+1} - {sesi_selesai+1}"
        })
        
    return pd.DataFrame(data_jadwal)

def generate_smart_individual(sesi_kuliah, jumlah_ruang, jumlah_timeslot):
    individu = []
    jadwal_terpakai = set()
    jadwal_dosen = set()
    
    for sesi in sesi_kuliah:
        sks = sesi['sks']
        dosen = sesi['dosen']
        valid_rooms = sesi['valid_rooms'] 
        
        valid = False
        for _ in range(50):
            r = random.choice(valid_rooms) if valid_rooms else random.randint(0, jumlah_ruang-1)
            t = random.randint(0, jumlah_timeslot - sks)
            bentrok = False
            for j in range(sks):
                w_aktif = t + j
                if (r, w_aktif) in jadwal_terpakai or (dosen, w_aktif) in jadwal_dosen:
                    bentrok = True
                    break
            if not bentrok:
                individu.append((r, t))
                for j in range(sks):
                    jadwal_terpakai.add((r, t+j))
                    jadwal_dosen.add((dosen, t+j))
                valid = True
                break
        if not valid:
            r = random.choice(valid_rooms) if valid_rooms else random.randint(0, jumlah_ruang-1)
            t = random.randint(0, jumlah_timeslot - sks)
            individu.append((r, t))
    return individu

def hitung_fitness(solusi, sesi_kuliah, jumlah_timeslot):
    pelanggaran = 0
    jadwal_terpakai = set()
    jadwal_dosen = set()

    for i in range(len(solusi)):
        id_ruang, id_waktu = solusi[i]
        sks = sesi_kuliah[i]['sks']
        dosen = sesi_kuliah[i]['dosen']
        
        for j in range(sks):
            waktu_aktif = id_waktu + j
            if waktu_aktif >= jumlah_timeslot:
                pelanggaran += 1
                continue
            if (id_ruang, waktu_aktif) in jadwal_terpakai:
                pelanggaran += 1
            else:
                jadwal_terpakai.add((id_ruang, waktu_aktif))
            if (dosen, waktu_aktif) in jadwal_dosen:
                pelanggaran += 1
            else:
                jadwal_dosen.add((dosen, waktu_aktif))

    fitness = 1.0 / (1.0 + pelanggaran)
    return fitness, pelanggaran

# ==========================================
# 3. ENGINE UTAMA PARTICLE SWARM OPTIMIZATION (PSO)
# ==========================================
def run_pso(sesi_kuliah, jumlah_ruang, jumlah_timeslot, num_particles, max_iter, w, c1, c2):
    start_time = time.time()
    num_dims = len(sesi_kuliah)
    if num_dims == 0: return 1.0, 0, 0.0, []
    
    partikel = [generate_smart_individual(sesi_kuliah, jumlah_ruang, jumlah_timeslot) for _ in range(num_particles)]
    pbest = copy.deepcopy(partikel)
    pbest_fitness = [0] * num_particles
    
    gbest = None
    gbest_fitness = 0
    gbest_pelanggaran = float('inf')

    total_pull = w + c1 + c2
    prob_w = w / total_pull
    prob_pbest = c1 / total_pull
    prob_gbest = c2 / total_pull

    for iterasi in range(max_iter):
        for i in range(num_particles):
            fit, pel = hitung_fitness(partikel[i], sesi_kuliah, jumlah_timeslot)
            if fit > pbest_fitness[i]:
                pbest_fitness[i], pbest[i] = fit, copy.deepcopy(partikel[i])
            if fit > gbest_fitness:
                gbest_fitness, gbest, gbest_pelanggaran = fit, copy.deepcopy(partikel[i]), pel
                
        if gbest_fitness == 1.0: 
            print(f"-> Solusi Sempurna ditemukan pada Iterasi ke-{iterasi+1}!")
            break
            
        for i in range(num_particles):
            for d in range(num_dims):
                rand_val = random.random()
                
                if rand_val < prob_gbest:
                    partikel[i][d] = gbest[d]
                elif rand_val < prob_gbest + prob_pbest:
                    partikel[i][d] = pbest[i][d]
                else:
                    if random.random() < 0.5: 
                        d2 = random.randint(0, num_dims-1)
                        if d != d2 and sesi_kuliah[d]['sks'] == sesi_kuliah[d2]['sks']:
                            r_d1, t_d1 = partikel[i][d]
                            r_d2, t_d2 = partikel[i][d2]
                            valid_rooms_d1 = sesi_kuliah[d]['valid_rooms']
                            valid_rooms_d2 = sesi_kuliah[d2]['valid_rooms']
                            
                            if (not valid_rooms_d1 or r_d2 in valid_rooms_d1) and (not valid_rooms_d2 or r_d1 in valid_rooms_d2):
                                partikel[i][d], partikel[i][d2] = partikel[i][d2], partikel[i][d]
                    else:
                        sks = sesi_kuliah[d]['sks']
                        valid_rooms = sesi_kuliah[d]['valid_rooms']
                        r_baru = random.choice(valid_rooms) if valid_rooms else random.randint(0, jumlah_ruang-1)
                        partikel[i][d] = (r_baru, random.randint(0, jumlah_timeslot - sks))

    return gbest_fitness, gbest_pelanggaran, time.time() - start_time, gbest

# ==========================================
# 4. EKSEKUSI DI GOOGLE COLAB
# ==========================================
if __name__ == "__main__":
    print("==================================================")
    print("🦅 MENJALANKAN OPTIMASI JADWAL: PARTICLE SWARM (PSO)")
    print("==================================================")
    
    try:
        sesi_kuliah, ruangan = load_and_prepare_data(FILE_EXCEL)
        print(f"✔ Dataset Berhasil Dimuat.")
        print(f"✔ Total Kelas yang akan dijadwalkan: {len(sesi_kuliah)}")
        print(f"✔ Total Ruangan Tersedia: {len(ruangan)}")
        print(f"✔ Total Batas Maksimal Timeslot Mingguan: {JUMLAH_TIMESLOT} ({len(HARI_LIST)} Hari x {len(JAM_LIST)} Sesi)")
        print("--------------------------------------------------")
        print("Proses Optimasi Berjalan...")
        
        pso_fit, pso_pel, pso_time, pso_solusi = run_pso(
            sesi_kuliah, len(ruangan), JUMLAH_TIMESLOT, 
            NUM_PARTICLES, MAX_ITER, W_INERTIA, C1_COGNITIVE, C2_SOCIAL
        )
        
        df_hasil_pso = decode_jadwal_ke_dataframe(pso_solusi, sesi_kuliah, ruangan, JUMLAH_TIMESLOT, HARI_LIST, JAM_LIST)
        
        print("\n================ HASIL EVALUASI ================")
        print(f"⏱️ Waktu Komputasi    : {pso_time:.2f} detik")
        print(f"❌ Sisa Pelanggaran  : {pso_pel} Kasus Bentrok")
        print(f"🎯 Nilai Fitness Teori: {pso_fit:.6f}")
        
        total_kelas = len(sesi_kuliah)
        kerapian = (max(0, total_kelas - pso_pel) / total_kelas) * 100
        print(f"📈 Kerapian Jadwal   : {kerapian:.1f}%")
        print("==================================================")
        
        nama_output = "Hasil_Jadwal_PSO_S1.xlsx"
        df_hasil_pso.to_excel(nama_output, index=False)
        print(f"💾 File jadwal berhasil disimpan dengan nama: '{nama_output}'")
        
        print("\n👀 Sampel 5 Baris Hasil Penjadwalan:")
        print(df_hasil_pso[['Status', 'Kode MK', 'Mata Kuliah', 'Dosen Pengampu', 'Ruang', 'Hari', 'Jam Mulai', 'Jam Selesai']].head(5).to_string())

    except Exception as e:
        print(f"\n❌ Terjadi Kesalahan: {e}")