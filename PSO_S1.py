import pandas as pd
import random
import time
import copy
from datetime import datetime, timedelta

# ==========================================
# 1. KONFIGURASI INPUT & PARAMETER
# ==========================================
FILE_EXCEL = "3 Sheet Dataset S1 GA dan PSO2.xlsx" 
JENJANG = "S1"

# Hari disesuaikan hanya Senin sampai Jumat
INPUT_HARI = "Senin, Selasa, Rabu, Kamis, Jumat"

# Slot jam tetap dari 07.30 s.d 17.05 (Interval 35 menit per SKS)
INPUT_JAM = (
    "07.30, 08.05, 08.40, 09.15, 09.50, 10.25, 11.00, 11.35, "
    "13.00, 13.35, 14.10, 14.45, 15.20, 15.55, 16.30, 17.05"
)

# Parameter Spesifik PSO (Disetarakan dengan kekuatan GA)
NUM_PARTICLES = 100  
MAX_ITER = 300      
W_INERTIA = 0.4      # Bobot eksplorasi acak (diarahkan ke jadwal bentrok)
C1_COGNITIVE = 1.5   # Tarikan memori P-Best
C2_SOCIAL = 2.0      # Tarikan memori G-Best

# Proses List Hari dan Jam
HARI_LIST = [x.strip() for x in INPUT_HARI.split(",") if x.strip()]
JAM_LIST = [x.strip() for x in INPUT_JAM.split(",") if x.strip()]
SESI_PER_HARI = len(JAM_LIST)
JUMLAH_TIMESLOT = len(HARI_LIST) * SESI_PER_HARI

# ==========================================
# 2. FUNGSI BACKEND & PREPROCESSING (DISETARAKAN DENGAN GA)
# ==========================================
def load_and_prepare_data(file_path):
    df_ajar = pd.read_excel(file_path, sheet_name='Data Bidang Ajar')
    df_kelas = pd.read_excel(file_path, sheet_name='Data Kelas')
    df_ruang = pd.read_excel(file_path, sheet_name='Data Ruang')

    df_kelas['SKS'] = pd.to_numeric(df_kelas['SKS'], errors='coerce').fillna(0).astype(int)
    df_kelas = df_kelas[df_kelas['SKS'] > 0]
    
    ajar_dict = df_ajar.groupby('Kode Mata Kuliah')['Kode Dosen'].apply(list).to_dict()
    kode_to_nama_dosen = dict(zip(df_ajar['Kode Dosen'], df_ajar['Nama Dosen']))
    
    # Membaca ruangan secara unik (Menghindari bug duplikasi fisik ruang)
    ruang_raw = df_ruang['Ruang'].astype(str).tolist()
    jurusan_raw = df_ruang['Jurusan'].astype(str).tolist()
    
    ruangan = []
    ruang_to_unique_idx = {}
    
    for r in ruang_raw:
        r_norm = r.strip()
        if r_norm not in ruang_to_unique_idx:
            ruang_to_unique_idx[r_norm] = len(ruangan)
            ruangan.append(r_norm)
            
    jurusan_to_ruang_idx = {}
    for r, jur in zip(ruang_raw, jurusan_raw):
        jur_norm = jur.strip().lower()
        r_norm = r.strip()
        unique_idx = ruang_to_unique_idx[r_norm]
        
        if jur_norm not in jurusan_to_ruang_idx:
            jurusan_to_ruang_idx[jur_norm] = set()
        jurusan_to_ruang_idx[jur_norm].add(unique_idx)
        
    for jur in jurusan_to_ruang_idx:
        jurusan_to_ruang_idx[jur] = list(jurusan_to_ruang_idx[jur])
    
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
            jurusan_kelas = str(row['Jurusan']).strip()
            jurusan_norm = jurusan_kelas.lower()
            
            valid_rooms = jurusan_to_ruang_idx.get(jurusan_norm, list(range(len(ruangan))))
                
            sesi_list.append({
                'id_sesi': index,
                'kode_mk': kode_mk,
                'nama_mk': row['Nama Mata Kuliah'],
                'sks': row['SKS'],
                'dosen': dosen_terpilih,        
                'nama_dosen': nama_lengkap_dosen, 
                'jurusan': jurusan_kelas,
                'valid_rooms': valid_rooms
            })
        return sesi_list

    return proses_sesi(df_kelas), ruangan

def get_valid_timeslots(sks, jumlah_timeslot):
    """Mencegah kelas menyeberang ke hari berikutnya"""
    return [t for t in range(jumlah_timeslot) if (t % SESI_PER_HARI) + sks <= SESI_PER_HARI]

def decode_jadwal_ke_dataframe(solusi, sesi_kuliah, ruangan, jumlah_timeslot, hari_list, jam_list):
    peta_ruang = {}
    peta_dosen = {}
    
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
        lintas_hari = (id_waktu % SESI_PER_HARI) + sks > SESI_PER_HARI
        
        for j in range(sks):
            w_aktif = id_waktu + j
            if w_aktif < jumlah_timeslot:
                if len(peta_ruang.get((id_ruang, w_aktif), [])) > 1: bentrok_ruang = True
                if len(peta_dosen.get((dosen, w_aktif), [])) > 1: bentrok_dosen = True
            else:
                lintas_hari = True
                
        errs = []
        if bentrok_ruang: errs.append("Ruang")
        if bentrok_dosen: errs.append("Dosen")
        if lintas_hari: errs.append("Lintas Hari")
        
        status = f"❌ Bentrok {' & '.join(errs)}" if errs else "✅ Aman"
        
        hari_idx = id_waktu // SESI_PER_HARI
        sesi_mulai = id_waktu % SESI_PER_HARI
        sesi_selesai_idx = sesi_mulai + sks - 1
        
        nama_hari = hari_list[hari_idx] if hari_idx < len(hari_list) else "Luar Jadwal"
        jam_mulai = jam_list[sesi_mulai] if sesi_mulai < len(jam_list) else "Luar Jam"
        
        # Kalkulasi tepat jam selesai (mengakomodasi jeda istirahat)
        if jam_mulai != "Luar Jam" and sesi_selesai_idx < len(jam_list):
            try:
                jam_selesai_slot_terakhir = jam_list[sesi_selesai_idx]
                waktu_terakhir = datetime.strptime(jam_selesai_slot_terakhir, "%H.%M")
                jam_selesai = (waktu_terakhir + timedelta(minutes=35)).strftime("%H.%M")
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
            'Ket. Sesi': f"Sesi {sesi_mulai+1} - {sesi_selesai_idx+1}"
        })
        
    return pd.DataFrame(data_jadwal)

def generate_random_individual(sesi_kuliah, jumlah_ruang, jumlah_timeslot):
    individu = []
    # Dibuat benar-benar acak agar PSO bergerak dan memetakan ruang pencarian, 
    # tidak dibypass dengan greedy algorithm di awal.
    for sesi in sesi_kuliah:
        sks = sesi['sks']
        valid_rooms = sesi['valid_rooms'] 
        valid_t_options = get_valid_timeslots(sks, jumlah_timeslot)
        
        if not valid_t_options: valid_t_options = [0]
        
        r = random.choice(valid_rooms) if valid_rooms else random.randint(0, jumlah_ruang-1)
        t = random.choice(valid_t_options)
        individu.append((r, t))
    return individu

# ==========================================
# 3. ENGINE DISCRETE PSO & PENILAIAN FITNESS
# ==========================================
def cari_indeks_konflik(solusi, sesi_kuliah, jumlah_timeslot):
    """Mencari persis di indeks mana kelas-kelas saling bertabrakan"""
    jadwal_terpakai = {}
    jadwal_dosen = {}
    konflik_idx = set()

    for i in range(len(solusi)):
        id_ruang, id_waktu = solusi[i]
        sks = sesi_kuliah[i]['sks']
        dosen = sesi_kuliah[i]['dosen']
        
        if (id_waktu % SESI_PER_HARI) + sks > SESI_PER_HARI:
            konflik_idx.add(i)
            
        for j in range(sks):
            waktu_aktif = id_waktu + j
            
            if waktu_aktif >= jumlah_timeslot:
                konflik_idx.add(i)
                continue
                
            if (id_ruang, waktu_aktif) in jadwal_terpakai: 
                konflik_idx.add(i)
                konflik_idx.add(jadwal_terpakai[(id_ruang, waktu_aktif)])
            else: 
                jadwal_terpakai[(id_ruang, waktu_aktif)] = i
                
            if (dosen, waktu_aktif) in jadwal_dosen: 
                konflik_idx.add(i)
                konflik_idx.add(jadwal_dosen[(dosen, waktu_aktif)])
            else: 
                jadwal_dosen[(dosen, waktu_aktif)] = i

    return list(konflik_idx)

def hitung_fitness(solusi, sesi_kuliah, jumlah_timeslot):
    pelanggaran = len(cari_indeks_konflik(solusi, sesi_kuliah, jumlah_timeslot))
    return 1.0 / (1.0 + pelanggaran), pelanggaran

def run_pso(sesi_kuliah, jumlah_ruang, jumlah_timeslot, num_particles, max_iter, w, c1, c2):
    start_time = time.time()
    num_dims = len(sesi_kuliah)
    if num_dims == 0: return 1.0, 0, 0.0, []
    
    # Inisialisasi Partikel Acak
    partikel = [generate_random_individual(sesi_kuliah, jumlah_ruang, jumlah_timeslot) for _ in range(num_particles)]
    pbest = copy.deepcopy(partikel)
    pbest_fitness = [0] * num_particles
    
    gbest = None
    gbest_fitness = 0
    gbest_pelanggaran = float('inf')

    # Normalisasi Probabilitas (Discrete PSO Vector Mapping)
    total_pull = w + c1 + c2
    prob_gbest = c2 / total_pull
    prob_pbest = c1 / total_pull
    # Sisa dari probabilitas (prob_w) digunakan untuk eksplorasi inersia

    for iterasi in range(max_iter):
        for i in range(num_particles):
            fit, pel = hitung_fitness(partikel[i], sesi_kuliah, jumlah_timeslot)
            if fit > pbest_fitness[i]:
                pbest_fitness[i], pbest[i] = fit, copy.deepcopy(partikel[i])
            if fit > gbest_fitness:
                gbest_fitness, gbest, gbest_pelanggaran = fit, copy.deepcopy(partikel[i]), pel
                
        if gbest_fitness == 1.0: 
            print(f"Iterasi {iterasi+1:03d}/{max_iter} | Pelanggaran: {gbest_pelanggaran:03d} | Fitness: {gbest_fitness:.6f} (Sempurna!)")
            break
            
        for i in range(num_particles):
            # Cek kelas mana yang saat ini sedang bentrok di partikel ini
            kelas_bentrok = cari_indeks_konflik(partikel[i], sesi_kuliah, jumlah_timeslot)
            
            for d in range(num_dims):
                rand_val = random.random()
                
                # Mengikuti posisi partikel terbaik global (G-Best)
                if rand_val < prob_gbest:
                    partikel[i][d] = gbest[d]
                    
                # Mengikuti posisi partikel terbaik personal (P-Best)
                elif rand_val < prob_gbest + prob_pbest:
                    partikel[i][d] = pbest[i][d]
                    
                # Eksplorasi Inersia / Acak
                else:
                    # Trik Cerdas: Hanya lakukan pergerakan eksplorasi drastis jika kelas ini sedang bentrok.
                    # Mempertahankan struktur yang sudah baik agar PSO tidak menghancurkan jadwal yang sudah rapi.
                    if d in kelas_bentrok:
                        sks = sesi_kuliah[d]['sks']
                        valid_rooms = sesi_kuliah[d]['valid_rooms']
                        valid_t_options = get_valid_timeslots(sks, jumlah_timeslot)
                        
                        r_baru = random.choice(valid_rooms) if valid_rooms else random.randint(0, jumlah_ruang-1)
                        t_baru = random.choice(valid_t_options) if valid_t_options else 0
                        partikel[i][d] = (r_baru, t_baru)

        if (iterasi + 1) % 10 == 0:
            print(f"Iterasi {iterasi+1:03d}/{max_iter} | Pelanggaran: {gbest_pelanggaran:03d} | Fitness: {gbest_fitness:.6f}")

    return gbest_fitness, gbest_pelanggaran, time.time() - start_time, gbest

# ==========================================
# 4. EKSEKUSI UTAMA
# ==========================================
if __name__ == "__main__":
    print("==================================================")
    print("🦅 MENJALANKAN OPTIMASI JADWAL: PARTICLE SWARM (PSO)")
    print("==================================================")
    
    try:
        sesi_kuliah, ruangan = load_and_prepare_data(FILE_EXCEL)
        print(f"✔ Dataset Berhasil Dimuat.")
        print(f"✔ Total Kelas yang akan dijadwalkan: {len(sesi_kuliah)}")
        print(f"🏠 Total Ruangan Fisik Unik: {len(ruangan)}")
        print(f"✔ Total Batas Maksimal Timeslot Mingguan: {JUMLAH_TIMESLOT} ({len(HARI_LIST)} Hari x {len(JAM_LIST)} Sesi)")
        print("--------------------------------------------------")
        print("Proses Optimasi Berjalan...\n")
        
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
        
        nama_output = f"Hasil_Jadwal_PSO_{JENJANG}.xlsx"
        df_hasil_pso.to_excel(nama_output, index=False)
        print(f"💾 File jadwal berhasil disimpan dengan nama: '{nama_output}'")

    except Exception as e:
        print(f"\n❌ Terjadi Kesalahan: {e}")