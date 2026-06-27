import pandas as pd
import random
import time
import copy
from datetime import datetime, timedelta

# ==========================================
# KONFIGURASI PARAMETER (GA S2)
# ==========================================
FILE_EXCEL = "3 Sheet Dataset S2 GA dan PSO.xlsx" 
JENJANG = "S2" 

# Pengaturan Waktu Kuliah S2 (Senin - Sabtu)
HARI_LIST = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu"]
JAM_LIST = [
    "15.00", "15.35", "16.10", "16.45", "17.20", # Sesi 1 - 5 (Sore)
    "18.30", "19.05", "19.40", "20.15"           # Sesi 6 - 9 (Malam, setelah Maghrib)
]
SESI_PER_HARI = len(JAM_LIST)

# Parameter GA (Mode Memetic/Hybrid untuk 0 Bentrok)
POP_SIZE = 100      
MAX_GEN = 500      
CR_RATE = 0.85      
MUT_RATE = 0.5      
T_SIZE = 5          

# ==========================================
# FUNGSI BACKEND & PREPROCESSING
# ==========================================
def load_and_prepare_data(file_path):
    df_ajar = pd.read_excel(file_path, sheet_name='Data Bidang Ajar')
    df_kelas = pd.read_excel(file_path, sheet_name='Data Kelas')
    df_ruang = pd.read_excel(file_path, sheet_name='Data Ruang')

    df_kelas['SKS'] = pd.to_numeric(df_kelas['SKS'], errors='coerce').fillna(0).astype(int)
    df_kelas = df_kelas[df_kelas['SKS'] > 0]
    
    ajar_dict = df_ajar.groupby('Kode Mata Kuliah')['Kode Dosen'].apply(list).to_dict()
    kode_to_nama_dosen = dict(zip(df_ajar['Kode Dosen'], df_ajar['Nama Dosen']))
    
    # Pemetaan Ruangan Unik (Cegah Ilusi Duplikasi Ruang)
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
    """Mencegah kelas malam meluber ke hari esoknya"""
    return [t for t in range(jumlah_timeslot) if (t % SESI_PER_HARI) + sks <= SESI_PER_HARI]

def decode_jadwal_ke_dataframe(solusi, sesi_kuliah, ruangan, jumlah_timeslot):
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
        
        nama_hari = HARI_LIST[hari_idx] if hari_idx < len(HARI_LIST) else "Luar Jadwal"
        jam_mulai = JAM_LIST[sesi_mulai] if sesi_mulai < len(JAM_LIST) else "Luar Jam"
        
        # Kalkulasi durasi akurat yang bisa menjembatani jeda Maghrib S2
        if jam_mulai != "Luar Jam" and sesi_selesai_idx < len(JAM_LIST):
            try:
                jam_selesai_slot_terakhir = JAM_LIST[sesi_selesai_idx]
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
    # Menginisiasi populasi awal secara acak murni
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
# MESIN MUTASI CERDAS & HITUNG FITNESS
# ==========================================
def cari_indeks_konflik(solusi, sesi_kuliah, jumlah_timeslot):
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

def tournament_selection(populasi, fitness_scores, t_size):
    terpilih_idx = random.sample(range(len(populasi)), t_size)
    best_idx = max(terpilih_idx, key=lambda idx: fitness_scores[idx])
    return copy.deepcopy(populasi[best_idx])

def run_ga(sesi_kuliah, jumlah_ruang, jumlah_timeslot, pop_size, max_gen, cr_rate, mut_rate, t_size):
    start_time = time.time()
    num_genes = len(sesi_kuliah)
    if num_genes == 0: return 1.0, 0, 0.0, []
    
    populasi = [generate_random_individual(sesi_kuliah, jumlah_ruang, jumlah_timeslot) for _ in range(pop_size)]
    
    best_fitness = 0
    best_pelanggaran = float('inf')
    best_chromosome = None

    for gen in range(max_gen):
        fitness_scores = []
        for ind in populasi:
            fit, pel = hitung_fitness(ind, sesi_kuliah, jumlah_timeslot)
            fitness_scores.append(fit)
            if fit > best_fitness:
                best_fitness, best_pelanggaran, best_chromosome = fit, pel, copy.deepcopy(ind)
                
        if best_fitness == 1.0: 
            print(f"Generasi {gen+1:03d}/{max_gen} | Pelanggaran: {best_pelanggaran:03d} | Fitness: {best_fitness:.6f} (Sempurna!)")
            break
            
        new_population = []
        sorted_pop = [x for _, x in sorted(zip(fitness_scores, populasi), key=lambda pair: pair[0], reverse=True)]
        new_population.extend(copy.deepcopy(sorted_pop[:2]))
        
        while len(new_population) < pop_size:
            parent1 = tournament_selection(populasi, fitness_scores, t_size)
            parent2 = tournament_selection(populasi, fitness_scores, t_size)
            
            if random.random() < cr_rate:
                cross_point = random.randint(1, num_genes-1)
                child = parent1[:cross_point] + parent2[cross_point:]
            else:
                child = copy.deepcopy(parent1) if random.random() < 0.5 else copy.deepcopy(parent2)
            
            # Mutasi Terarah (Hanya merombak mata kuliah S2 yang sedang bentrok)
            if random.random() < mut_rate:
                kelas_bentrok = cari_indeks_konflik(child, sesi_kuliah, jumlah_timeslot)
                
                if kelas_bentrok:
                    jml_rombak = max(1, int(len(kelas_bentrok) * 0.5))
                    target_mutasi = random.sample(kelas_bentrok, k=min(jml_rombak, len(kelas_bentrok)))
                    
                    for mut_idx in target_mutasi:
                        sks = sesi_kuliah[mut_idx]['sks']
                        valid_rooms = sesi_kuliah[mut_idx]['valid_rooms']
                        valid_t_options = get_valid_timeslots(sks, jumlah_timeslot)
                        
                        r_baru = random.choice(valid_rooms) if valid_rooms else random.randint(0, jumlah_ruang-1)
                        t_baru = random.choice(valid_t_options) if valid_t_options else 0
                        child[mut_idx] = (r_baru, t_baru)
                else:
                    mut_idx = random.randint(0, num_genes-1)
                    sks = sesi_kuliah[mut_idx]['sks']
                    valid_rooms = sesi_kuliah[mut_idx]['valid_rooms']
                    valid_t_options = get_valid_timeslots(sks, jumlah_timeslot)
                    child[mut_idx] = (random.choice(valid_rooms) if valid_rooms else random.randint(0, jumlah_ruang-1), 
                                      random.choice(valid_t_options) if valid_t_options else 0)
                
            new_population.append(child)
        populasi = new_population
        
        if (gen + 1) % 10 == 0:
            print(f"Generasi {gen+1:03d}/{max_gen} | Pelanggaran: {best_pelanggaran:03d} | Fitness: {best_fitness:.6f}")

    return best_fitness, best_pelanggaran, time.time() - start_time, best_chromosome

# ==========================================
# BLOK EKSEKUSI UTAMA
# ==========================================
if __name__ == "__main__":
    print(f"Mencoba membaca file: {FILE_EXCEL}...")
    try:
        sesi_kuliah, ruangan = load_and_prepare_data(FILE_EXCEL)
        jumlah_timeslot = len(HARI_LIST) * SESI_PER_HARI
        
        print(f"\n📊 Status [S2]: Ditemukan {len(sesi_kuliah)} Kelas S2 untuk dijadwalkan.")
        print(f"🏠 Total Ruangan Fisik Unik: {len(ruangan)}")
        print(f"⏰ Total Kapasitas Waktu S2: {jumlah_timeslot} Slot Sesi Mingguan ({len(HARI_LIST)} Hari x {SESI_PER_HARI} Sesi).")
        print("\n🚀 Memulai Proses Genetic Algorithm (GA) untuk S2...")
        print("-" * 50)
        
        ga_fit, ga_pel, ga_time, ga_jadwal = run_ga(
            sesi_kuliah, len(ruangan), jumlah_timeslot, 
            POP_SIZE, MAX_GEN, CR_RATE, MUT_RATE, T_SIZE
        )
        
        print("-" * 50)
        print("✅ Proses GA S2 Selesai!")
        print("📈 HASIL EVALUASI GA S2:")
        print(f" Waktu Komputasi : {ga_time:.2f} detik")
        print(f" Sisa Bentrok    : {ga_pel} Kasus")
        
        df_hasil = decode_jadwal_ke_dataframe(
            ga_jadwal, sesi_kuliah, ruangan, jumlah_timeslot
        )
        
        nama_file_output = f"Hasil_Jadwal_GA_{JENJANG}.xlsx"
        df_hasil.to_excel(nama_file_output, index=False)
        print(f"\n💾 Jadwal S2 telah berhasil di-export ke: {nama_file_output}")
        
    except Exception as e:
        print(f"\n❌ Terjadi kesalahan: {e}")