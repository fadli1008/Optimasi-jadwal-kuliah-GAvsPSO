import streamlit as st
import pandas as pd
import numpy as np
import random
import time
import copy
import io 

# ==========================================
# KONFIGURASI HALAMAN STREAMLIT
# ==========================================
st.set_page_config(page_title="Optimasi Penjadwalan S1 & S2", layout="wide")

st.title("🎓 Sistem Optimasi Penjadwalan Mata Kuliah")
st.subheader("Studi Komparatif: Genetic Algorithm (GA) vs Particle Swarm Optimization (PSO)")
st.caption("Universitas Bengkulu - Developed by Elisa")
st.markdown("---")

# ==========================================
# FUNGSI BACKEND & DECODER
# ==========================================
@st.cache_data
def load_and_prepare_data(file_path):
    df_ajar = pd.read_excel(file_path, sheet_name='Data Bidang Ajar')
    df_kelas = pd.read_excel(file_path, sheet_name='Data Kelas')
    df_ruang = pd.read_excel(file_path, sheet_name='Data Ruang')

    df_kelas['SKS'] = pd.to_numeric(df_kelas['SKS'], errors='coerce').fillna(0).astype(int)
    df_kelas = df_kelas[df_kelas['SKS'] > 0]
    
    mask_praktikum = df_kelas['Nama Mata Kuliah'].astype(str).str.contains('praktikum|praktek|praktik', case=False, na=False)
    df_teori = df_kelas[~mask_praktikum]
    df_praktikum = df_kelas[mask_praktikum]
    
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
        # Menghitung total kelas yang dibuka untuk tiap Mata Kuliah
        mk_class_counts = df_target['Kode Mata Kuliah'].value_counts().to_dict()
        mk_class_idx = {k: 0 for k in mk_class_counts}

        for index, row in df_target.iterrows():
            kode_mk = row['Kode Mata Kuliah']
            num_classes = mk_class_counts.get(kode_mk, 1)
            curr_class_idx = mk_class_idx[kode_mk]
            
            if kode_mk in ajar_dict and len(ajar_dict[kode_mk]) > 0:
                dosen_list = ajar_dict[kode_mk]
                
                # LOGIKA TEAM TEACHING: Membagi proporsional daftar dosen ke dalam jumlah kelas
                chunk_size = len(dosen_list) / num_classes
                start_idx = int(curr_class_idx * chunk_size)
                end_idx = int((curr_class_idx + 1) * chunk_size)
                
                assigned_dosen = dosen_list[start_idx:end_idx]
                
                # Jaga-jaga jika jumlah kelas LEBIH BANYAK dari jumlah dosen
                # (misal 3 kelas, tapi cuma ada 1 dosen), maka kembali ke mode gilir
                if not assigned_dosen: 
                    assigned_dosen = [dosen_list[curr_class_idx % len(dosen_list)]]
            else:
                assigned_dosen = [f"DUMMY-{kode_mk}"]
                
            # Mengubah list dosen menjadi Tuple agar bisa dibaca fungsi hitung_fitness
            dosen_tuple = tuple(assigned_dosen)
            
            # Mengambil nama lengkap semua dosen dan menggabungkannya dengan koma
            nama_lengkap_list = [kode_to_nama_dosen.get(d, d) for d in assigned_dosen]
            nama_dosen_str = ", ".join(nama_lengkap_list)
            
            jurusan_kelas = str(row['Jurusan']).strip().lower()
            valid_rooms = jurusan_to_ruang_idx.get(jurusan_kelas, list(range(len(ruangan))))
                
            sesi_list.append({
                'id_sesi': index,
                'kode_mk': kode_mk,
                'nama_mk': row['Nama Mata Kuliah'],
                'sks': row['SKS'],
                'dosen': dosen_tuple,          # Sekarang berisi >1 dosen
                'nama_dosen': nama_dosen_str,  # String gabungan untuk UI
                'jurusan': row['Jurusan'],
                'valid_rooms': valid_rooms
            })
            
            mk_class_idx[kode_mk] += 1
            
        return sesi_list

    sesi_kuliah = proses_sesi(df_teori)
    sesi_praktikum = proses_sesi(df_praktikum)
    
    return sesi_kuliah, ruangan, sesi_praktikum

def decode_jadwal_ke_dataframe(solusi, sesi_kuliah, ruangan, jumlah_timeslot, sesi_praktikum, hari_list, jam_list):
    peta_ruang = {}
    peta_dosen = {}
    jumlah_sesi_per_hari = len(jam_list)
    
    for i, (id_ruang, id_waktu) in enumerate(solusi):
        sks = sesi_kuliah[i]['sks']
        dosen_tuple = sesi_kuliah[i]['dosen']
        for j in range(sks):
            w_aktif = id_waktu + j
            if w_aktif < jumlah_timeslot:
                if (id_ruang, w_aktif) not in peta_ruang: peta_ruang[(id_ruang, w_aktif)] = []
                peta_ruang[(id_ruang, w_aktif)].append(i)
                # Petakan jadwal untuk SETIAP dosen di dalam kelas tersebut
                for d in dosen_tuple:
                    if (d, w_aktif) not in peta_dosen: peta_dosen[(d, w_aktif)] = []
                    peta_dosen[(d, w_aktif)].append(i)

    data_jadwal = []
    
    for i, (id_ruang, id_waktu) in enumerate(solusi):
        sesi = sesi_kuliah[i]
        sks = sesi['sks']
        dosen_tuple = sesi['dosen']
        
        bentrok_ruang = False
        bentrok_dosen = False
        for j in range(sks):
            w_aktif = id_waktu + j
            if w_aktif < jumlah_timeslot:
                if len(peta_ruang.get((id_ruang, w_aktif), [])) > 1: bentrok_ruang = True
                # Cek bentrok untuk SETIAP dosen di kelas
                for d in dosen_tuple:
                    if len(peta_dosen.get((d, w_aktif), [])) > 1: bentrok_dosen = True
            else:
                bentrok_ruang = True 
                
        if bentrok_ruang and bentrok_dosen:
            status = "❌ Bentrok Ruang & Dosen"
        elif bentrok_ruang:
            status = "⚠️ Bentrok Ruang"
        elif bentrok_dosen:
            status = "⚠️ Bentrok Dosen"
        else:
            status = "✅ Aman"
        
        hari_idx = id_waktu // jumlah_sesi_per_hari
        sesi_mulai = id_waktu % jumlah_sesi_per_hari
        sesi_selesai = sesi_mulai + sks - 1
        
        nama_hari = hari_list[hari_idx] if hari_idx < len(hari_list) else "Luar Jadwal"
        jam_mulai = jam_list[sesi_mulai] if sesi_mulai < len(jam_list) else "Luar Jam"
        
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
            'Ket. Sesi': f"Sesi {sesi_mulai+1} - {sesi_selesai+1}"
        })
        
    for sesi in sesi_praktikum:
        data_jadwal.append({
            'Status': '🛠️ Praktikum (Lab)',
            'Kode MK': sesi['kode_mk'],
            'Mata Kuliah': sesi['nama_mk'],
            'SKS': sesi['sks'],
            'Dosen Pengampu': sesi['nama_dosen'], 
            'Jurusan Pengampu': sesi['jurusan'],
            'Ruang': 'Diatur Lab',
            'Hari': 'Diatur Lab',
            'Jam Mulai': '-',
            'Ket. Sesi': '-'
        })
        
    return pd.DataFrame(data_jadwal)

def color_bentrok(row):
    if row['Status'] == '✅ Aman':
        return [''] * len(row) 
    elif row['Status'] == '🛠️ Praktikum (Lab)':
        return ['background-color: #e6f2ff; color: #004080; font-style: italic'] * len(row) 
    else:
        return ['background-color: #ffcccc; color: #990000; font-weight: bold'] * len(row) 

def generate_smart_individual(sesi_kuliah, jumlah_ruang, jumlah_timeslot):
    individu = []
    jadwal_terpakai = set()
    jadwal_dosen = set()
    
    for sesi in sesi_kuliah:
        sks = sesi['sks']
        dosen_tuple = sesi['dosen']
        valid_rooms = sesi['valid_rooms'] 
        
        valid = False
        for _ in range(50):
            if not valid_rooms: 
                r = random.randint(0, jumlah_ruang-1)
            else:
                r = random.choice(valid_rooms) 
            t = random.randint(0, jumlah_timeslot - sks)
            bentrok = False
            for j in range(sks):
                w_aktif = t + j
                if (r, w_aktif) in jadwal_terpakai:
                    bentrok = True
                    break
                # Pastikan TIDAK ADA satupun dosen di tim ini yang jadwalnya bentrok
                for d in dosen_tuple:
                    if (d, w_aktif) in jadwal_dosen:
                        bentrok = True
                        break
                if bentrok: break
                
            if not bentrok:
                individu.append((r, t))
                for j in range(sks):
                    jadwal_terpakai.add((r, t+j))
                    for d in dosen_tuple:
                        jadwal_dosen.add((d, t+j))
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
        dosen_tuple = sesi_kuliah[i]['dosen']
        for j in range(sks):
            waktu_aktif = id_waktu + j
            if waktu_aktif >= jumlah_timeslot:
                pelanggaran += 1
                continue
            if (id_ruang, waktu_aktif) in jadwal_terpakai:
                pelanggaran += 1
            else:
                jadwal_terpakai.add((id_ruang, waktu_aktif))
                
            # Cek pelanggaran untuk SEMUA dosen di kelas tersebut
            for d in dosen_tuple:
                if (d, waktu_aktif) in jadwal_dosen:
                    pelanggaran += 1
                else:
                    jadwal_dosen.add((d, waktu_aktif))

    total_kelas = len(sesi_kuliah)
    if total_kelas == 0: return 0.0, 0
    fitness = max(0.0, (total_kelas - pelanggaran) / total_kelas) 
    return fitness, pelanggaran

def tournament_selection(populasi, fitness_scores, t_size):
    terpilih_idx = random.sample(range(len(populasi)), t_size)
    best_idx = max(terpilih_idx, key=lambda idx: fitness_scores[idx])
    return copy.deepcopy(populasi[best_idx])

def run_ga(sesi_kuliah, jumlah_ruang, jumlah_timeslot, pop_size, max_gen, cr_rate, mut_rate, t_size):
    start_time = time.time()
    num_genes = len(sesi_kuliah)
    if num_genes == 0: return 1.0, 0, 0.0, []
    
    populasi = [generate_smart_individual(sesi_kuliah, jumlah_ruang, jumlah_timeslot) for _ in range(pop_size)]
    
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
        if best_fitness == 1.0: break
            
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
            
            if random.random() < mut_rate: 
                mut_idx = random.randint(0, num_genes-1)
                sks = sesi_kuliah[mut_idx]['sks']
                valid_rooms = sesi_kuliah[mut_idx]['valid_rooms']
                r_baru = random.choice(valid_rooms) if valid_rooms else random.randint(0, jumlah_ruang-1)
                child[mut_idx] = (r_baru, random.randint(0, jumlah_timeslot - sks))
                
            new_population.append(child)
        populasi = new_population

    return best_fitness, best_pelanggaran, time.time() - start_time, best_chromosome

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
        if gbest_fitness == 1.0: break
            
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

def convert_df_to_excel(df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Jadwal Optimasi')
    return output.getvalue()

# ==========================================
# INISIALISASI MEMORI (SESSION STATE)
# ==========================================
if 'jenjang_aktif' not in st.session_state:
    st.session_state.jenjang_aktif = "S1 (Sarjana)"
if 'optimasi_selesai' not in st.session_state:
    st.session_state.optimasi_selesai = False

# ==========================================
# UI & INTERAKSI PENGGUNA
# ==========================================
col_top1, col_top2 = st.columns(2)

with col_top1:
    st.write("### ⚙️ Pengaturan Dasar")
    jenjang = st.radio("🎓 Pilih Profil Jenjang:", ["S1 (Sarjana)", "S2 (Magister)"], horizontal=True)
    
    if jenjang != st.session_state.jenjang_aktif:
        st.session_state.jenjang_aktif = jenjang
        st.session_state.optimasi_selesai = False

    pop_size = st.slider("Jumlah Populasi / Partikel", min_value=10, max_value=100, value=50, step=10)
    max_iter = st.slider("Maksimal Generasi / Iterasi", min_value=10, max_value=200, value=100, step=10)
    
with col_top2:
    st.write("### 📅 Konfigurasi Dataset (Dinamis)")
    
    if jenjang == "S1 (Sarjana)":
        def_file = "3 Sheet Dataset S1 GA dan PSO2.xlsx"
        def_hari = "Senin, Selasa, Rabu, Kamis, Jumat"
        def_jam = "08.00, 08.50, 09.40, 10.30, 11.20, 13.00, 13.50, 14.40"
    else:
        def_file = "3 Sheet Dataset S2 GA dan PSO.xlsx" 
        def_hari = "Senin, Selasa, Rabu, Kamis, Jumat, Sabtu"
        def_jam = "15.00, 15.50, 16.40, 17.30, 19.00"

    file_excel = st.text_input("📁 Nama File Excel:", def_file)
    input_hari = st.text_area("📆 Daftar Hari (pisahkan koma):", def_hari, height=68)
    input_jam = st.text_area("⏱️ Daftar Jam/Sesi (pisahkan koma):", def_jam, height=68)

    hari_list = [x.strip() for x in input_hari.split(",") if x.strip()]
    jam_list = [x.strip() for x in input_jam.split(",") if x.strip()]
    jumlah_timeslot = len(hari_list) * len(jam_list)

st.write("### 🔬 Parameter Lanjutan Algoritma")
with st.expander("Klik untuk mengatur parameter GA & PSO secara spesifik", expanded=False):
    col_ga_param, col_pso_param = st.columns(2)
    with col_ga_param:
        st.markdown("**🧬 Genetic Algorithm (GA)**")
        ui_cr = st.slider("Crossover Rate (CR)", 0.0, 1.0, 0.8, 0.05, help="Peluang terjadinya kawin silang antar gen.")
        ui_mr = st.slider("Mutation Rate (MR)", 0.0, 1.0, 0.2, 0.05, help="Peluang gen untuk diacak ulang.")
        ui_ts = st.number_input("Tournament Size", min_value=2, max_value=20, value=5, help="Jumlah individu yang diadu untuk mencari induk terbaik.")
    
    with col_pso_param:
        st.markdown("**🦅 Particle Swarm Optimization (PSO)**")
        ui_w = st.slider("Inertia Weight (w)", 0.0, 1.0, 0.5, 0.1, help="Kecenderungan partikel melakukan eksplorasi mandiri (termasuk Permutasi/Swap).")
        ui_c1 = st.slider("Cognitive (c1)", 0.0, 3.0, 1.5, 0.1, help="Kecenderungan partikel mengingat posisi terbaiknya (P-Best).")
        ui_c2 = st.slider("Social (c2)", 0.0, 3.0, 2.0, 0.1, help="Kecenderungan partikel mengikuti kawanan terbaik (G-Best).")

mulai = st.button("🚀 Mulai Optimasi Komparatif", use_container_width=True)

try:
    sesi_kuliah, ruangan, sesi_praktikum = load_and_prepare_data(file_excel)
    
    st.info(f"📊 **Status Pembacaan Dataset:**  Ditemukan **{len(sesi_kuliah)}** Kelas Teori (Reguler) dan **{len(sesi_praktikum)}** Kelas Praktikum (Lab) yang siap dijadwalkan ke dalam **{jumlah_timeslot}** Timeslot maksimal.")

    if mulai:
        with st.spinner(f"Menjalankan Genetic Algorithm (GA) untuk {jenjang}..."):
            ga_fit, ga_pel, ga_time, ga_jadwal = run_ga(sesi_kuliah, len(ruangan), jumlah_timeslot, pop_size, max_iter, ui_cr, ui_mr, ui_ts)
            st.session_state.ga_fit, st.session_state.ga_pel, st.session_state.ga_time, st.session_state.ga_jadwal = ga_fit, ga_pel, ga_time, ga_jadwal
            
        with st.spinner(f"Menjalankan Particle Swarm Optimization (PSO) untuk {jenjang}..."):
            pso_fit, pso_pel, pso_time, pso_jadwal = run_pso(sesi_kuliah, len(ruangan), jumlah_timeslot, pop_size, max_iter, ui_w, ui_c1, ui_c2)
            st.session_state.pso_fit, st.session_state.pso_pel, st.session_state.pso_time, st.session_state.pso_jadwal = pso_fit, pso_pel, pso_time, pso_jadwal
            
        st.session_state.opt_hari_list = hari_list
        st.session_state.opt_jam_list = jam_list
        st.session_state.opt_jumlah_timeslot = jumlah_timeslot
        st.session_state.optimasi_selesai = True

    if st.session_state.optimasi_selesai:
        st.markdown("---")
        st.write(f"### 📈 Hasil Evaluasi Komparatif ({jenjang})")
        
        col_ga, col_pso = st.columns(2)
        
        with col_ga:
            st.success("🧬 Genetic Algorithm (GA)")
            st.metric(label="Waktu Komputasi", value=f"{st.session_state.ga_time:.2f} s")
            st.metric(label="Sisa Bentrok (Pelanggaran)", value=f"{st.session_state.ga_pel} Kasus")
            st.caption(f"Tingkat Akurasi (Fitness): {st.session_state.ga_fit:.4f} / 1.0000")
            st.progress(st.session_state.ga_fit, text="Akurasi Penjadwalan")
            
        with col_pso:
            st.info("🦅 Particle Swarm Optimization (PSO)")
            st.metric(label="Waktu Komputasi", value=f"{st.session_state.pso_time:.2f} s")
            st.metric(label="Sisa Bentrok (Pelanggaran)", value=f"{st.session_state.pso_pel} Kasus")
            st.caption(f"Tingkat Akurasi (Fitness): {st.session_state.pso_fit:.4f} / 1.0000")
            st.progress(st.session_state.pso_fit, text="Akurasi Penjadwalan")
            
        st.markdown("---")
        st.write("### 📅 Pemetaan Jadwal Hasil Optimasi")
        
        format_unduh = st.radio("Pilihan Format Unduhan:", ["Excel (.xlsx)", "CSV (.csv)"], horizontal=True)
        
        tab1, tab2 = st.tabs(["📋 Hasil Jadwal PSO", "📋 Hasil Jadwal GA"])
        
        with tab1:
            if len(st.session_state.pso_jadwal) > 0:
                df_pso = decode_jadwal_ke_dataframe(st.session_state.pso_jadwal, sesi_kuliah, ruangan, st.session_state.opt_jumlah_timeslot, sesi_praktikum, st.session_state.opt_hari_list, st.session_state.opt_jam_list)
                st.dataframe(df_pso.style.apply(color_bentrok, axis=1), use_container_width=True, hide_index=True)
                
                if format_unduh == "Excel (.xlsx)":
                    st.download_button(label="📥 Unduh Jadwal PSO (Excel)", data=convert_df_to_excel(df_pso), file_name=f'Jadwal_PSO_{jenjang[:2]}.xlsx', mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', key="pso_ex")
                else:
                    st.download_button(label="📥 Unduh Jadwal PSO (CSV)", data=df_pso.to_csv(index=False).encode('utf-8'), file_name=f'Jadwal_PSO_{jenjang[:2]}.csv', mime='text/csv', key="pso_csv")
            
        with tab2:
            if len(st.session_state.ga_jadwal) > 0:
                df_ga = decode_jadwal_ke_dataframe(st.session_state.ga_jadwal, sesi_kuliah, ruangan, st.session_state.opt_jumlah_timeslot, sesi_praktikum, st.session_state.opt_hari_list, st.session_state.opt_jam_list)
                st.dataframe(df_ga.style.apply(color_bentrok, axis=1), use_container_width=True, hide_index=True)
                
                if format_unduh == "Excel (.xlsx)":
                    st.download_button(label="📥 Unduh Jadwal GA (Excel)", data=convert_df_to_excel(df_ga), file_name=f'Jadwal_GA_{jenjang[:2]}.xlsx', mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', key="ga_ex")
                else:
                    st.download_button(label="📥 Unduh Jadwal GA (CSV)", data=df_ga.to_csv(index=False).encode('utf-8'), file_name=f'Jadwal_GA_{jenjang[:2]}.csv', mime='text/csv', key="ga_csv")

except Exception as e:
    st.error(f"Terjadi kesalahan saat memproses data: {e}")
    st.warning("Pastikan nama file Excel yang diketik sudah benar dan file tersebut berada di folder yang sama dengan app.py.")