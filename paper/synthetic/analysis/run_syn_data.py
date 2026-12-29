import numpy as np
from itertools import islice
import pickle
from datetime import datetime
import time
from statsmodels.tsa.stattools import acf

from isttc.acfunc import acf_pearsonr_trial_avg, acf_sttc_trial_avg, acf_sttc_trial_concat, acf_sttc
from isttc.tau import fit_single_exp, func_single_exp
from config.load_config import folder
from isttc.spike_utils import bin_spike_train

# ========== Parameters ==========
# ACF calculation params
fs = 1000  # data sampling frequency in Hz
n_lags = 20 # number of lags to calculate autocorrelation # 20
bin_size = int(50 * fs / 1000) # in ms # 50
sttc_dt_full = int(25 * fs / 1000) # dt for iSTTC on full signal and on concat trials, in ms # 25
sttc_dt_avg = int(50 * (fs / 1000) - 1) # dt for iSTTC in trial-averaged style (like PearsonR)
m_iterations = 1 # number of trials sampling iterations

# File paths
dataset_folder = folder('synthetic', 'data')
results_folder = folder('synthetic', 'trial_timing')

# results_folder = folder('synthetic', 'results', 'param_fr_alpha_tau_comp_time/full_signal')

# Execution flags
calculate_acf_full = False
calculate_sttc_full = False
calculate_trials_pearsonr = True
calculate_trials_sttc_avg = False
calculate_trials_sttc_concat = True

# ========== Main ==========
if __name__ == "__main__":

    # === Classic ACF Analysis ===
    if calculate_acf_full:
        print('[FULL] Starting ACF...')
        with open(dataset_folder + 'length450.pkl', 'rb') as f:
            data = pickle.load(f)
        spike_trains = data['spike_trains']
        duration_ms = data['duration_ms']
        print(f'[INFO] Loaded {len(spike_trains)} spike trains')

        # bin
        all_binned = [
            bin_spike_train(
                [int(spike) for spike in st],
                bin_width=bin_size,
                duration=duration_ms[i],
                verbose=False,
            )
            for i, st in enumerate(spike_trains)
        ]
        # get acf
        acf_full_l = []
        acf_elapsed_time_l = []
        for idx, binned in enumerate(all_binned[:1000]):
            if idx % 100 == 0:
                print(f'[ACF] Processing unit {idx}')
            start = time.perf_counter()
            acf_unit = acf(binned, nlags=n_lags)
            elapsed_acf = time.perf_counter() - start
            acf_elapsed_time_l.append(elapsed_acf)
            acf_full_l.append(acf_unit)
        # get tau
        acf_results = {}
        for idx, acf_vals in enumerate(acf_full_l):
            if idx % 100 == 0:
                print(f'[ACF] Fitting unit {idx + 1}/{len(acf_full_l)} ({datetime.now()})')
            start = time.perf_counter()
            fit = fit_single_exp(acf_vals, start_index=1, model=func_single_exp)
            elapsed_fit = time.perf_counter() - start
            acf_results[idx] = {
                'taus': {
                    'tau': fit[2], 'tau_lower': fit[3][0], 'tau_upper': fit[3][1],
                    'fit_r_squared': fit[4], 'explained_var': fit[5],
                    'popt': fit[0], 'pcov': fit[1], 'log_message': fit[6]
                },
                'acf': acf_vals,
                'elapsed_time_acf': acf_elapsed_time_l[idx],
                'elapsed_time_tau_fit': elapsed_fit
            }
            if idx % 100 == 0:
                print(f'elapsed_acf {acf_elapsed_time_l[idx]}, elapsed_time_tau_fit {elapsed_fit}')
        # save
        with open(results_folder + 'acf_full_50ms_20lags_dict_450ms.pkl', "wb") as f:
            pickle.dump(acf_results, f)

    # === iSTTC Analysis ===
    if calculate_sttc_full:
        print('[FULL] Starting iSTTC...')
        with open(dataset_folder + 'length450.pkl', 'rb') as f:
            data = pickle.load(f)
        spike_trains = data['spike_trains']
        duration_ms = data['duration_ms']
        print(f'[INFO] Loaded {len(spike_trains)} spike trains')

        # get acf
        isttc_full_l = []
        acf_elapsed_time_l = []
        for idx, st in enumerate(spike_trains[:1000]):
            if idx % 100 == 0:
                print(f'[iSTTC] Processing unit {idx}')
            st_int = np.asarray([int(spike) for spike in st])
            start = time.perf_counter()
            acf_unit = acf_sttc(
                st_int,
                n_lags=n_lags,
                lag_shift=bin_size,
                sttc_dt=sttc_dt_full,
                duration=duration_ms[idx],
                verbose=False,
            )
            elapsed_acf = time.perf_counter() - start
            acf_elapsed_time_l.append(elapsed_acf)
            isttc_full_l.append(acf_unit)
            if idx % 10 == 0:
                print(f'elapsed_acf {elapsed_acf}')
        # get tau
        isttc_results = {}
        for idx, acf_vals in enumerate(isttc_full_l):
            if idx % 100 == 0:
                print(f'[iSTTC] Fitting unit {idx + 1}/{len(isttc_full_l)} ({datetime.now()})')
            start = time.perf_counter()
            fit = fit_single_exp(acf_vals, start_index=1, model=func_single_exp)
            elapsed_fit = time.perf_counter() - start
            isttc_results[idx] = {
                'taus': {
                    'tau': fit[2], 'tau_lower': fit[3][0], 'tau_upper': fit[3][1],
                    'fit_r_squared': fit[4], 'explained_var': fit[5],
                    'popt': fit[0], 'pcov': fit[1], 'log_message': fit[6]
                },
                'acf': acf_vals,
                'elapsed_time_acf': acf_elapsed_time_l[idx],
                'elapsed_time_tau_fit': elapsed_fit
            }
            if idx % 100 == 0:
                print(f'elapsed_acf {acf_elapsed_time_l[idx]}, elapsed_time_tau_fit {elapsed_fit}')
        # save
        with open(results_folder + 'acf_isttc_full_50ms_20lags_dict_450ms.pkl', "wb") as f:
            pickle.dump(isttc_results, f)

    # === Pearsonr Trial Avg ===
    if calculate_trials_pearsonr:
        print('[TRIAL] Starting Pearsonr trial avg...')
        with open(dataset_folder + 'trials100_binned.pkl', 'rb') as f:
            trial_binned_dict_full = pickle.load(f)
        trial_binned_dict = trial_binned_dict_full['trial_dict']
        n_trials_all = trial_binned_dict_full['n_trials']
        trial_lens_all = trial_binned_dict_full['trial_lens']

        pearsonr_results = {}
        start_idx, stop_idx = 0, 1000 # len(trial_binned_dict)
        for i, (k, v) in enumerate(islice(trial_binned_dict.items(), start_idx, stop_idx), start=1):
            print(f'[TRIAL] Pearsonr - Unit {k} ({i}/{stop_idx - start_idx}, {datetime.now()}')
            n_trials = n_trials_all[k]
            trial_len = trial_lens_all[k]
            n_lags = int(trial_len / bin_size)
            print(f'\nn_trials: {n_trials}, trial_len: {trial_len}, n_lags: {n_lags}')

            pearsonr_taus_l, pearsonr_acf_l, pearsonr_acf_matrix_l = [], [], []
            elapsed_acf_l, elapsed_fit_l = [], []
            for m in range(m_iterations):
                if (m % 50) == 0:
                    print(f'Sampling iteration {m}')
                spikes_trials_binned = trial_binned_dict[k][m]

                start = time.perf_counter()
                acf_matrix, acf_avg = acf_pearsonr_trial_avg(
                    spikes_trials_binned,
                    n_lags=n_lags,
                    verbose=False,
                )
                elapsed_acf = time.perf_counter() - start
                elapsed_acf_l.append(elapsed_acf)

                start = time.perf_counter()
                fit = fit_single_exp(acf_avg, start_index=1, model=func_single_exp)
                elapsed_fit = time.perf_counter() - start
                elapsed_fit_l.append(elapsed_fit)

                pearsonr_taus_l.append({
                    'tau': fit[2], 'tau_lower': fit[3][0], 'tau_upper': fit[3][1],
                    'fit_r_squared': fit[4], 'explained_var': fit[5],
                    'popt': fit[0], 'pcov': fit[1], 'log_message': fit[6]
                })
                pearsonr_acf_l.append(acf_avg)
                pearsonr_acf_matrix_l.append(acf_matrix)
            pearsonr_results[k] = {'taus': pearsonr_taus_l,
                                   'acf': pearsonr_acf_l,
                                   'acf_matrix': pearsonr_acf_matrix_l,
                                   'elapsed_time_acf': elapsed_acf_l,
                                   'elapsed_time_tau_fit': elapsed_fit_l}

        with open(results_folder + 'pearsonr_trial_avg_50ms_dict_100.pkl', "wb") as f:
            pickle.dump(pearsonr_results, f)

    # === iSTTC Trial Avg ===
    if calculate_trials_sttc_avg:
        print('[TRIAL] Starting iSTTC trial avg...')
        with open(dataset_folder + 'trials60.pkl', 'rb') as f:
            trial_dict_full = pickle.load(f)
        trial_dict = trial_dict_full['trial_dict']
        n_trials_all = trial_dict_full['n_trials']
        trial_lens_all = trial_dict_full['trial_lens']

        isttc_avg_results = {}
        start_idx, stop_idx = 0, 1000 # len(trial_dict)
        for i, (k, v) in enumerate(islice(trial_dict.items(), start_idx, stop_idx), start=1):
            print(f'[TRIAL] iSTTC avg - Unit {k} ({i}/{stop_idx - start_idx}, {datetime.now()}')
            n_trials = n_trials_all[k]
            trial_len = trial_lens_all[k]
            n_lags = int(trial_len / bin_size)
            print(f'\nn_trials: {n_trials}, trial_len: {trial_len}, n_lags: {n_lags}')

            isttc_avg_taus_l, isttc_avg_acf_l, isttc_avg_acf_matrix_l = [], [], []
            for m in range(m_iterations):
                if (m % 50) == 0:
                    print(f'Sampling iteration {m}')
                spikes_trials = trial_dict[k][m]
                acf_matrix, acf_avg = acf_sttc_trial_avg(spikes_trials,
                                                         n_lags=n_lags,
                                                         bin_width=bin_size,
                                                         sttc_dt=sttc_dt_avg,
                                                         trial_spacing=int(150 * (fs / 1000)), # 150 ms is default
                                                         verbose=False)
                fit = fit_single_exp(acf_avg, start_index=1, model=func_single_exp)
                isttc_avg_taus_l.append({
                    'tau': fit[2], 'tau_lower': fit[3][0], 'tau_upper': fit[3][1],
                    'fit_r_squared': fit[4], 'explained_var': fit[5],
                    'popt': fit[0], 'pcov': fit[1], 'log_message': fit[6]
                })
                isttc_avg_acf_l.append(acf_avg)
                isttc_avg_acf_matrix_l.append(acf_matrix)
            isttc_avg_results[k] = {'taus': isttc_avg_taus_l,
                                    'acf': isttc_avg_acf_l,
                                    'acf_matrix': isttc_avg_acf_matrix_l}

        with open(results_folder + 'sttc_trial_avg_50ms_dict.pkl', "wb") as f:
            pickle.dump(isttc_avg_results, f)

    # === iSTTC Trial Concat ===
    if calculate_trials_sttc_concat:
        print('[TRIAL] Starting iSTTC trial concat...')
        with open(dataset_folder + 'trials100.pkl', 'rb') as f:
            trial_dict_full = pickle.load(f)
        trial_dict = trial_dict_full['trial_dict']
        n_trials_all = trial_dict_full['n_trials']
        trial_lens_all = trial_dict_full['trial_lens']

        isttc_concat_results = {}
        start_idx, stop_idx = 0, 1000 # len(trial_dict)
        for i, (k, v) in enumerate(islice(trial_dict.items(), start_idx, stop_idx), start=1):
            print(f'[TRIAL] iSTTC concat - Unit {k} ({i}/{stop_idx - start_idx}, {datetime.now()}')
            n_trials = n_trials_all[k]
            trial_len = trial_lens_all[k]
            n_lags = int(trial_len / bin_size)
            print(f'\nn_trials: {n_trials}, trial_len: {trial_len}, n_lags: {n_lags}')

            isttc_concat_taus_l, isttc_concat_acf_l= [], []
            elapsed_acf_l, elapsed_fit_l = [], []
            for m in range(m_iterations):
                if (m % 50) == 0:
                    print(f'Sampling iteration {m}')
                spikes_trials = trial_dict[k][m]

                start = time.perf_counter()
                acf_concat = acf_sttc_trial_concat(spikes_trials,
                                                   n_lags=n_lags,
                                                   lag_shift=bin_size,
                                                   sttc_dt=sttc_dt_full,
                                                   trial_duration=trial_len,
                                                   trial_spacing=int(3*trial_len * (fs / 1000)), # 3 is default
                                                   verbose=False)
                elapsed_acf = time.perf_counter() - start
                elapsed_acf_l.append(elapsed_acf)

                start = time.perf_counter()
                fit = fit_single_exp(acf_concat, start_index=1, model=func_single_exp)
                elapsed_fit = time.perf_counter() - start
                elapsed_fit_l.append(elapsed_fit)

                isttc_concat_taus_l.append({
                    'tau': fit[2], 'tau_lower': fit[3][0], 'tau_upper': fit[3][1],
                    'fit_r_squared': fit[4], 'explained_var': fit[5],
                    'popt': fit[0], 'pcov': fit[1], 'log_message': fit[6]
                })
                isttc_concat_acf_l.append(acf_concat)
            isttc_concat_results[k] = {'taus': isttc_concat_taus_l,
                                       'acf': isttc_concat_acf_l,
                                       'elapsed_time_acf': elapsed_acf_l,
                                       'elapsed_time_tau_fit': elapsed_fit_l}

        with open(results_folder + 'sttc_trial_concat_50ms_dict_100.pkl', "wb") as f:
            pickle.dump(isttc_concat_results, f)









