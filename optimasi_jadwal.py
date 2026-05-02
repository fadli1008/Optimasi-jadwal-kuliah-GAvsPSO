import pandas as pd
import numpy as np
import random
import time
import copy

# ==========================================
# 1. TAHAP DATA PREPARATION
# ==========================================
def load_and_prepare_data(file_path):
    print("[INFO] Membaca dataset dan mendistribusikan beban dosen...")
    df_ajar = pd.read_excel(file_path, sheet_name='Data Bidang Ajar')
    df_kelas = pd.read_excel(file_path, sheet_name='Data Kelas')
    df_ruang = pd.read_excel(file_path, sheet_name='Data Ruang')

    df_kelas['SKS'] = pd.to_numeric(df_kelas['SKS'], errors='coerce').fillna(0).astype(int)
    df_kelas = df_kelas[df_kelas['SKS'] > 0]
    
    ajar_dict = df_ajar.groupby('Kode Mata Kuliah')['Kode Dosen'].apply(list).to_dict()
    
    sesi_kuliah = []
    course_dosen_idx = {} 
    
    for index, row in df_kelas.iterrows():
        kode_mk = row['Kode Mata Kuliah']
        if kode_mk in ajar_dict and len(ajar_dict[kode_mk]) > 0:
            if kode_mk not in course_dosen_idx:
                course_dosen_idx[kode_mk] = 0
            dosen_list = ajar_dict[kode_mk]
            dosen_terpilih = dosen_list[course_dosen_idx[kode_mk] % len(dosen_list)]
            course_dosen_idx[kode_mk] += 1
        else:
            dosen_terpilih = f"DUMMY-{kode_mk}"
            
        sesi_kuliah.append({
            'id_sesi': index,
            'kode_mk': kode_mk,
            'sks': row['SKS'],
            'dosen': dosen_terpilih,
            'jurusan': row['Jurusan']
        })
    
    ruangan = df_ruang['Ruang'].tolist()
    jumlah_timeslot = 40 
    
    print(f"[INFO] Total Sesi Kuliah (Kelas): {len(sesi_kuliah)}")
    print(f"[INFO] Total Ruangan: {len(ruangan)}")
    
    return sesi_kuliah, ruangan, jumlah_timeslot

# ==========================================
# 2. HEURISTIC INITIALIZATION (Senjata Rahasia)
# ==========================================
def generate_smart_individual(sesi_kuliah, jumlah_ruang, jumlah_timeslot):
    individu = []
    jadwal_terpakai = set()
    jadwal_dosen = set()
    
    for sesi in sesi_kuliah:
        sks = sesi['sks']
        dosen = sesi['dosen']
        
        valid = False
        # Coba tebak 50 kali untuk mencari slot yang benar-benar kosong
        for _ in range(50):
            r = random.randint(0, jumlah_ruang-1)
            t = random.randint(0, jumlah_timeslot - sks) # Cegah melebihi jam tutup
            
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
            # Jika tebakan 50x gagal (ruang sangat padat), taruh paksa (biar diselesaikan GA/PSO)
            r = random.randint(0, jumlah_ruang-1)
            t = random.randint(0, jumlah_timeslot - sks)
            individu.append((r, t))
            
    return individu

# ==========================================
# 3. EVALUASI FITNESS DENGAN DIAGNOSTIK
# ==========================================
def hitung_fitness(solusi, sesi_kuliah, jumlah_timeslot):
    pelanggaran_ruang = 0
    pelanggaran_dosen = 0
    jadwal_terpakai = set()
    jadwal_dosen = set()

    for i in range(len(solusi)):
        id_ruang, id_waktu = solusi[i]
        sks = sesi_kuliah[i]['sks']
        dosen = sesi_kuliah[i]['dosen']
        
        for j in range(sks):
            waktu_aktif = id_waktu + j
            
            if waktu_aktif >= jumlah_timeslot:
                pelanggaran_ruang += 1
                continue
                
            if (id_ruang, waktu_aktif) in jadwal_terpakai:
                pelanggaran_ruang += 1
            else:
                jadwal_terpakai.add((id_ruang, waktu_aktif))
                
            if (dosen, waktu_aktif) in jadwal_dosen:
                pelanggaran_dosen += 1
            else:
                jadwal_dosen.add((dosen, waktu_aktif))

    total_pelanggaran = pelanggaran_ruang + pelanggaran_dosen
    fitness = 1.0 / (1.0 + total_pelanggaran)
    return fitness, total_pelanggaran, pelanggaran_ruang, pelanggaran_dosen

# ==========================================
# 4. GENETIC ALGORITHM (GA)
# ==========================================
def run_ga(sesi_kuliah, jumlah_ruang, jumlah_timeslot, pop_size=50, max_gen=100):
    start_time = time.time()
    num_genes = len(sesi_kuliah)
    
    # Inisialisasi menggunakan Smart Initialization
    populasi = [generate_smart_individual(sesi_kuliah, jumlah_ruang, jumlah_timeslot) for _ in range(pop_size)]
        
    best_fitness = 0
    best_detail = (0, 0, 0)
    best_chromosome = None

    for gen in range(max_gen):
        fitness_scores = []
        for ind in populasi:
            fit, total_pel, pel_ruang, pel_dosen = hitung_fitness(ind, sesi_kuliah, jumlah_timeslot)
            fitness_scores.append(fit)
            if fit > best_fitness:
                best_fitness = fit
                best_detail = (total_pel, pel_ruang, pel_dosen)
                best_chromosome = copy.deepcopy(ind)
                
        if (gen + 1) % 20 == 0 or gen == 0:
            print(f"  -> [GA Progress] Generasi {gen + 1}/{max_gen} | Pelanggaran: {best_detail[0]} | Fitness: {best_fitness:.4f}")

        if best_fitness == 1.0: 
            print("  -> [GA] SOLUSI SEMPURNA (0 BENTROK) DITEMUKAN!")
            break
            
        new_population = []
        # Elitism: Simpan 2 individu terbaik
        sorted_pop = [x for _, x in sorted(zip(fitness_scores, populasi), key=lambda pair: pair[0], reverse=True)]
        new_population.extend(copy.deepcopy(sorted_pop[:2]))
        
        while len(new_population) < pop_size:
            parent1 = random.choice(sorted_pop[:10]) # Ambil dari top 10 terbaik
            parent2 = random.choice(sorted_pop[:10])
            
            cross_point = random.randint(1, num_genes-1)
            child = parent1[:cross_point] + parent2[cross_point:]
            
            # Mutasi adaptif
            if random.random() < 0.2: 
                mut_idx = random.randint(0, num_genes-1)
                sks = sesi_kuliah[mut_idx]['sks']
                child[mut_idx] = (random.randint(0, jumlah_ruang-1), random.randint(0, jumlah_timeslot - sks))
            new_population.append(child)
                
        populasi = new_population

    waktu_eksekusi = time.time() - start_time
    return best_fitness, best_detail, waktu_eksekusi, best_chromosome

# ==========================================
# 5. PARTICLE SWARM OPTIMIZATION (DISCRETE PSO)
# ==========================================
def run_pso(sesi_kuliah, jumlah_ruang, jumlah_timeslot, num_particles=50, max_iter=100):
    start_time = time.time()
    num_dims = len(sesi_kuliah)
    
    partikel = [generate_smart_individual(sesi_kuliah, jumlah_ruang, jumlah_timeslot) for _ in range(num_particles)]
    pbest = copy.deepcopy(partikel)
    pbest_fitness = [0] * num_particles
    
    gbest = None
    gbest_fitness = 0
    gbest_detail = (0, 0, 0)
    
    w, c1, c2 = 0.5, 1.5, 2.0 # Bobot di-tuning agar lebih fokus ke GBest

    for iterasi in range(max_iter):
        for i in range(num_particles):
            fit, total_pel, pel_ruang, pel_dosen = hitung_fitness(partikel[i], sesi_kuliah, jumlah_timeslot)
            
            if fit > pbest_fitness[i]:
                pbest_fitness[i] = fit
                pbest[i] = copy.deepcopy(partikel[i])
                
            if fit > gbest_fitness:
                gbest_fitness = fit
                gbest = copy.deepcopy(partikel[i])
                gbest_detail = (total_pel, pel_ruang, pel_dosen)

        if (iterasi + 1) % 20 == 0 or iterasi == 0:
            print(f"  -> [PSO Progress] Iterasi {iterasi + 1}/{max_iter} | Pelanggaran: {gbest_detail[0]} | Fitness: {gbest_fitness:.4f}")
                
        if gbest_fitness == 1.0:
            print("  -> [PSO] SOLUSI SEMPURNA (0 BENTROK) DITEMUKAN!")
            break
            
        for i in range(num_particles):
            for d in range(num_dims):
                r1, r2 = random.random(), random.random()
                prob_cognitive, prob_social = c1 * r1, c2 * r2
                
                if prob_social > max(prob_cognitive, w):
                    partikel[i][d] = gbest[d]
                elif prob_cognitive > max(prob_social, w):
                    partikel[i][d] = pbest[i][d]
                else:
                    if random.random() < 0.1: 
                        sks = sesi_kuliah[d]['sks']
                        partikel[i][d] = (random.randint(0, jumlah_ruang-1), random.randint(0, jumlah_timeslot - sks))

    waktu_eksekusi = time.time() - start_time
    return gbest_fitness, gbest_detail, waktu_eksekusi, gbest

# ==========================================
# 6. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    file_excel = "3 Sheet Dataset S1 GA dan PSO.xlsx" 
    
    try:
        sesi_kuliah, ruangan, jumlah_timeslot = load_and_prepare_data(file_excel)
        jumlah_ruang = len(ruangan)
        
        # Populasi diturunkan sedikit karena Inisialisasi Cerdas sudah sangat kuat
        pop_param = 50
        iter_param = 150
        
        print(f"\n[INFO] Menjalankan GA (Populasi: {pop_param}, Generasi: {iter_param})...")
        ga_fit, ga_det, ga_time, ga_jadwal = run_ga(sesi_kuliah, jumlah_ruang, jumlah_timeslot, pop_param, iter_param)
        
        print(f"\n[INFO] Menjalankan PSO (Partikel: {pop_param}, Iterasi: {iter_param})...")
        pso_fit, pso_det, pso_time, pso_jadwal = run_pso(sesi_kuliah, jumlah_ruang, jumlah_timeslot, pop_param, iter_param)
        
        print("\n" + "="*50)
        print("HASIL KOMPARASI ULTIMATE (DENGAN SMART INIT)")
        print("="*50)
        print(f"GENETIC ALGORITHM (GA):")
        print(f"- Waktu Komputasi    : {ga_time:.2f} detik")
        print(f"- Nilai Fitness      : {ga_fit:.6f}")
        print(f"- Total Pelanggaran  : {ga_det[0]}")
        print("-" * 50)
        print(f"PARTICLE SWARM OPTIMIZATION (PSO):")
        print(f"- Waktu Komputasi    : {pso_time:.2f} detik")
        print(f"- Nilai Fitness      : {pso_fit:.6f}")
        print(f"- Total Pelanggaran  : {pso_det[0]}")
        print("="*50)
        
    except Exception as e:
        print(f"[ERROR] Terjadi kesalahan: {e}")