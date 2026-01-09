import re
import os
import numpy as np
import pandas as pd
import math
import json

import matplotlib.pyplot as plt

from scipy.signal import find_peaks
from scipy.signal import savgol_filter
# median_absolute_deviation was moved/renamed across SciPy versions.
# Provide a safe import with a NumPy-based fallback to support multiple environments.
try:
    from scipy.stats import median_absolute_deviation
except Exception:
    def median_absolute_deviation(a, axis=None):
        """Fallback median absolute deviation implementation using NumPy.

        Returns the median of the absolute deviations from the median along the
        specified axis. Mirrors the SciPy function signature sufficiently for
        our use.
        """
        a = np.asarray(a)
        med = np.nanmedian(a, axis=axis)
        # Keep same behaviour for axis argument: compute abs dev from median
        return np.nanmedian(np.abs(a - med), axis=axis)
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from metatextile_mechanalyzer.pretreatment import utils_images as im
###########################
### TXT WRITING METHODS ###
###########################

# Write
def w(text_file,value):
    text_file.write('\n'+value)

# Add white line
def white_line(text_file,lines):
    text_file.write('\n')
    for i in range(lines):
        text_file.write('\n')

# Add seperate lines
def separ_line(text_file):
    text_file.write('-----------------------------------------------------------------------'+'\n')
    text_file.write('')


####################################
### DATA TREATMENT UTILS METHODS ###
####################################

"""
Method to detect the extensometer extraction area based on start and end inputs
Let some space before and after the extensometer extension area for before and after
slope adjustment

Parameters:
    - df: dataframe
    - start: starting of the displacement ROI region
    - end: end of the displacement ROI region
"""
def DetectExtensiometerBorder(df,start,end):
    
    y_smooth_roi = df["(N filtered)"].iloc[start:end+1]

    # Find peaks
    maxs, _ = find_peaks(y_smooth_roi, distance=5, prominence=0.2)
    mins, _ = find_peaks(-y_smooth_roi, distance=5, prominence=0.2)

    # Find the first and last max or min with respect to the original dataframe
    first_min_max = min(mins[0], maxs[0]) if mins.size > 0 and maxs.size > 0 else None
    last_min_max = max(mins[-1], maxs[-1]) if mins.size > 0 and maxs.size > 0 else None
    """
    print('--------------------------------')
    print('start: '+str(start)+', end:'+str(end))
    print('first_min_max: ',first_min_max+start,', last_min_max: ',last_min_max+start)
    #print('first_min_max --> first_min_max+start-1: ',df["(N filtered)"].iloc[first_min_max+start-1],', first_min_max+start: ',df["(N filtered)"].iloc[first_min_max+start],', first_min_max+start+1: ',df["(N filtered)"].iloc[first_min_max+start+1])
    #print('last_min_max --> last_min_max+start-1: ',df["(N filtered)"].iloc[last_min_max+start-1],', last_min_max+start: ',df["(N filtered)"].iloc[last_min_max+start],', last_min_max+start+1: ',df["(N filtered)"].iloc[last_min_max+start+1])
    """
    # Find the start and end points where the noise due to the extensometer extraction occurred
    pre_derivative = np.gradient(df["(N filtered)"].iloc[start:start+first_min_max+1], df["(mm)"].iloc[start:start+first_min_max+1])
    post_derivative = np.gradient(df["(N filtered)"].iloc[start+last_min_max:end+1], df["(mm)"].iloc[start+last_min_max:end+1])
    
    # Find the point where the change with the previous and after value is the greatest
    pre_mad = median_absolute_deviation(pre_derivative)
    post_mad = median_absolute_deviation(post_derivative)

    ### Get first value where the diff derivative is greater that x times (x*pre_mad)
    ## Predifined x times to 2
    percent = 0 if start == 0 else 2
    pre_point = np.where(np.abs(np.diff(pre_derivative))>np.abs(percent*pre_mad))[0][0]
    post_point = np.where(np.abs(np.diff(post_derivative))<np.abs(post_mad))[0][0]

    return [maxs+start,mins+start,pre_point+start,post_point+start+last_min_max]

"""
Method to normalize the extensometer extraction area with polynomial 
regression based on the tendency of previous and after parts

Parameters:
    - df: dataframe
    - start: starting of the displacement ROI region
    - point_start: first peak of the noise region
    - end: end of the displacement ROI region
    - point_end: last peak of the noise region
"""
def GetNoiseNormalizedData(df,start,end,point_start,point_end):
    df_copy = df.copy()

    # Extract data before point_start and after point_end for normalization
    data_before = df_copy.iloc[start:point_start+1]
    data_after = df_copy.iloc[point_end:end+1]
    
    # Shift the values after the noise by the difference at point_start and point_end
    shift_value = np.abs(df["(N filtered)"].iloc[point_start] - df["(N filtered)"].iloc[point_end])
    #print("Shift value: ", shift_value)
    data_after["(N filtered)"] += shift_value

    # Create a mask for the noise region
    noise_mask = (df["(mm)"] >= df["(mm)"].iloc[point_start]) & (df["(mm)"] <= df["(mm)"].iloc[point_end])

    # Extract the data for the noise region
    noise_data = df.loc[noise_mask]

    # Get previous and after slopes
    
    # Calculamos las pendientes usando regresión lineal simple
    # Pendiente antes del ruido (datos previos)
    X_before = data_before["(mm)"].values.reshape(-1, 1)
    y_before = data_before["(N filtered)"].values
    reg_before = LinearRegression().fit(X_before, y_before)
    slope_before = reg_before.coef_[0]
    
    # Pendiente después del ruido (datos posteriores)
    X_after = data_after["(mm)"].values.reshape(-1, 1)
    y_after = data_after["(N filtered)"].values
    reg_after = LinearRegression().fit(X_after, y_after)
    slope_after = reg_after.coef_[0]

    # Adjusted polynomial regression grade 2
    
    # Usamos la regresión polinomial de grado 2 para interpolar los valores en la región de ruido
    poly_reg_N = PolynomialFeatures(degree=2)

    # Entrenar el modelo con los datos antes y después
    X_train_N = poly_reg_N.fit_transform(pd.concat([data_before, data_after])["(mm)"].values.reshape(-1, 1))
    model_N = LinearRegression().fit(X_train_N, pd.concat([data_before, data_after])["(N filtered)"].values)

    # Predecir "(N filtered)" en la región de ruido
    X_pred_N = poly_reg_N.transform(df["(mm)"].iloc[point_start:point_end+1].values.reshape(-1, 1))
    noise_data["(N normalized)"] = model_N.predict(X_pred_N)
    
    # Fix with smooth slopes
    
    # Aplicar un ajuste suave usando las pendientes previas y posteriores
    X_noise = df["(mm)"].iloc[point_start:point_end+1].values
    y_noise_interp = noise_data["(N normalized)"].values
    
    # Ajustamos la primera parte de la región de ruido a la pendiente previa
    y_noise_interp[:3] = y_noise_interp[:3] - (slope_before * (X_noise[:3] - X_noise[0]))
    
    # Ajustamos la última parte de la región de ruido a la pendiente posterior
    y_noise_interp[-3:] = y_noise_interp[-3:] - (slope_after * (X_noise[-3:] - X_noise[-1]))
    
    # Aplicamos el shift a toda la interpolación para alinear con los datos "after"
    y_noise_interp += (df["(N filtered)"].iloc[point_start] - y_noise_interp[0])
    noise_data["(N normalized)"] = y_noise_interp

    # Dataframe update
    
    df["(N normalized)"] = df["(N filtered)"]
    df.loc[noise_mask, "(N normalized)"] = noise_data["(N normalized)"]
    
    # Añadir la diferencia de N después del punto_end para normalizar completamente
    new_shift_value = np.abs(noise_data["(N normalized)"].iloc[-1] - df["(N normalized)"].iloc[point_end+1])
    #print(new_shift_value)
    df["(N normalized)"][df["(N normalized)"].index > point_end] += new_shift_value
    
    return df["(N normalized)"]

# Delete extensometer extraction noise from test data
"""
Method to delete extensometer extraction noise from test data

Parameters:
    - df: dataframe
    - start_: starting of the displacement ROI region
    - end_: end of the displacement ROI region
    - figure to plot
"""
def DeleteNoiseRegion(df,start_,end_,ax):
    # Detect the extensometer extraction ROI
    if start_!=0:
        start = df[df["(mm)"]>=round(start_,5)]["(mm)"].index[0]
        end = df[(df["(mm)"]<=round(end_,5))].index[-1]
        
        # Plot vertical lines at the start and end points with different colors
        ax.axvline(x=df["(mm)"].iloc[start], color='orange', linestyle='--', label='Start Point')
        ax.axvline(x=df["(mm)"].iloc[end], color='#7E2F8E', linestyle='--', label='End Point')
        ext_points = DetectExtensiometerBorder(df,start,end)
        """
        print('------------------------------------------------')
        print('maxs: ',df.iloc[ext_points[0]])
        print('mins: ',df.iloc[ext_points[1]])
        print('point_start: ',df.iloc[ext_points[2]])
        print('point_end: ',df.iloc[ext_points[3]])
        print('------------------------------------------------')
        """
        ax.scatter(df["(mm)"].iloc[ext_points[0]], df["(N filtered)"].iloc[ext_points[0]], color='green',s=3, label='Maxs')
        ax.scatter(df["(mm)"].iloc[ext_points[1]], df["(N filtered)"].iloc[ext_points[1]], color='red',s=3,label='Mins')
        ax.scatter(df["(mm)"].iloc[ext_points[2]], df["(N filtered)"].iloc[ext_points[2]], color='magenta', s=30, label='starting point of ROI')
        ax.scatter(df["(mm)"].iloc[ext_points[3]], df["(N filtered)"].iloc[ext_points[3]], color='gold', s=30, label='ending point of ROI')
       

        #Get Normalized data for the noise region where the extensometer extraction happens
        df["(N normalized)"] = GetNoiseNormalizedData(df,start,end,ext_points[2],ext_points[3])
        ax.plot(df["(mm)"].iloc[ext_points[2]:ext_points[3]+1],df["(N normalized)"].iloc[ext_points[2]:ext_points[3]+1],label='N normalized in ROI',color='purple',linewidth=1)
        """
        if download is not None:
            download["(N normalized)"]=download["(N filtered)"]
            download["(N normalized)"]+= new_shift_value
        """
    else:
        #Get Normalized data
        df["(N normalized)"]=df["(N filtered)"]

def ShiftToZero(df):
     # Create a copy to avoid modifying the original DataFrame
    df_shifted = df.copy()
    df_shifted.reset_index(drop=True, inplace=True)  # Resetting the index to start from 0
    df_shifted["(N)"]-= df_shifted["(N)"].iloc[0]  # Adjust to the value at the detected row
    df_shifted["(N normalized)"] -= df_shifted["(N normalized)"].iloc[0]
    df_shifted["(mm)"] -= df_shifted["(mm)"].iloc[0]
    df_shifted["(mm/mm)"] -= df_shifted["(mm/mm)"].iloc[0]  # Adjust to the value at the detected row

    return df_shifted

def CleaningDisp(df,threshold):

    change_sign_rows_x = df[(df["(mm)"].shift(1) > df["(mm)"]) & ( df.index <= threshold)]

    # Determine the cutoff index
    if not change_sign_rows_x.empty:
        # Get the last problematic index
        index = change_sign_rows_x.index[-1]
        print(f"Cleaning detected due to displacement: {index}")
    else:
        # No problematic rows found
        index = df.index[0]
        print("No cleaning needed.")

    # Return the cleaned dataframe and the cutoff index
    df_treated = df.loc[index:].copy()

    return df_treated

def CleaningStarting(df,threshold):
    
    index_threshold = df.loc[df["(N normalized)"] >threshold*10].index[0]
    change_sign_rows_x = df[(df["(N normalized)"].shift(1) > df["(N normalized)"]) & ( df.index <= index_threshold)]
    #change_sign_rows_x = df[(df["(N normalized)"].shift(1) > df["(N normalized)"]) & ( df["(N normalized)"] <= 5*threshold)]
    index = df.loc[df["(N normalized)"] >threshold].index[0]
    index_ = 0

    if not change_sign_rows_x.empty:
        #index = change_sign_rows_x.index[-1] if len(change_sign_rows_x) > 0 else 0
        if change_sign_rows_x[("(N normalized)")].iloc[-1] > 0:
            index_ = change_sign_rows_x.index[-1]
        else:
            # Find the first positive value that comes after the last change sign row
            index_ = df.loc[df.index > change_sign_rows_x["(N normalized)"].idxmax(), "(N normalized)"].loc[df["(N normalized)"] > 0].index[0]
        #print('index: ',index)
    
    if index_>index: index = index_ 

    df_treated = df.loc[index:].copy()
    print(f'Indices to delete due to CleaningStarting: {index-df.index[0]}')
    return df_treated,index

def CleaningEnding(df,threshold,slope):
    # Clean end
    index = df.loc[df["(N normalized)"] >threshold].index[-1]
    index_ = df.index[-1]
    change_sign_rows_x_down = df[
        np.bitwise_and(
            df["(N normalized)"] < 10*threshold,
            df["(N normalized)"] >= 0
        ) &
        np.bitwise_or(
            np.abs(np.gradient(df["(N normalized)"], df["(mm)"])) < slope,
            df["(N normalized)"].shift(1) < df["(N normalized)"]
        )
    ]
    if not change_sign_rows_x_down.empty:

        index_ = change_sign_rows_x_down.index[0]
        
        #download_treated.reset_index(drop=True)  # Resetting the index_up to start from 0
    
    index = min(index_,index)
    print(f'Indices to delete due to CleaningEnding: {df.index[-1]-index}')
    df_treated = df.loc[:index].copy()
    
    
    return df_treated,index
"""
Method to 

Parameters:
    - higher_df: dataframe with higher lower value
    - lower_df: dataframe with lower lower value
    - download: True when higher_df is the download dataframe
"""
def CleaningY(higher_df,lower_df,download):
    # Guard against empty inputs
    if higher_df is None or lower_df is None:
        # Return an empty/unchanged lower_df and zero offset
        if lower_df is None:
            return lower_df, 0
        lower_df_cutted = lower_df.copy()
        lower_df_cutted.reset_index(drop=True, inplace=True)
        return lower_df_cutted, 0

    if higher_df.empty or lower_df.empty:
        lower_df_cutted = lower_df.copy()
        lower_df_cutted.reset_index(drop=True, inplace=True)
        return lower_df_cutted, 0

    # determine indices depending on whether we are treating download or upload
    if download:
        index_1 = 0
        index_2 = -1
    else:
        index_1 = -1
        index_2 = 0

    # safe default: start with first/last index depending on index_1
    try:
        index_up_pre = lower_df.index[index_1]
    except Exception:
        index_up_pre = lower_df.index[0]

    # Delete starting part of upload that is lower than the last value of download_treated
    try:
        higher_val = higher_df["(N normalized)"].iloc[index_2]
        lower_val = lower_df["(N normalized)"].iloc[index_1]
    except Exception:
        # If indexing failed for any reason, return the full lower_df
        lower_df_cutted = lower_df.copy()
        lower_df_cutted.reset_index(drop=True, inplace=True)
        return lower_df_cutted, 0

    if higher_val > lower_val:
        # find the cut index in the lower_df where it reaches the higher_df's last value
        match_idx = lower_df[lower_df["(N normalized)"] >= higher_val].index
        if match_idx.empty:
            # no match found: don't cut
            lower_df_cutted = lower_df.copy()
            lower_df_cutted.reset_index(drop=True, inplace=True)
            return lower_df_cutted, 0

        index_up_pre = match_idx[index_1]
        if download:
            print(f'Indices to delete due to CleaningY in upload: {index_up_pre - lower_df.index[index_1]}')
            lower_df_cutted = lower_df.loc[index_up_pre:].copy()
            lower_df_cutted.reset_index(drop=True, inplace=True)
        else:
            print(f'Indices to delete due to CleaningY in download: {lower_df.index[index_1] - index_up_pre}')
            lower_df_cutted = lower_df.loc[:index_up_pre].copy()
            lower_df_cutted.reset_index(drop=True, inplace=True)
    else:
        lower_df_cutted = lower_df.copy()
        lower_df_cutted.reset_index(drop=True, inplace=True)

    return lower_df_cutted, index_up_pre

def DetectDirectionChange(df,up):
    if up:
        # Detecta el primer cambio donde el valor de desplazamiento comienza a aumentar
        change_point = df["(mm)"].shift(1) > df["(mm)"]
    else:
        # Detecta el primer cambio donde el valor de desplazamiento comienza a disminuir
        change_point = df["(mm)"].shift(1) < df["(mm)"]

    # Filtra el DataFrame según el punto de cambio y devuelve el primer índice válido
    return df[change_point].first_valid_index()

def GetMultiCycleSections(df,first=False):

    if first:
        # Check if normalized force column already exists
        if "(N normalized)" not in df.columns:
            if "(N)" in df.columns:
                df["(N normalized)"] = savgol_filter(df["(N)"],15,3)
            else:
                raise ValueError("Neither '(N normalized)' nor '(N)' column found in data")
        
    index_down = DetectDirectionChange(df,True)
    upload = df.loc[:index_down-1].copy()
    remainder = df.loc[index_down:].copy()
    index_up= DetectDirectionChange(remainder,False)
    download = remainder.loc[:index_up].copy()
    
    # Remove rows when df["(mm)"] is duplicated
    upload = upload.drop_duplicates(subset=["(mm)"])
    download = download.drop_duplicates(subset=["(mm)"])

    #cycle = pd.concat([upload,download])
    remainder_cycles = df.loc[index_up:].copy()
    
    if index_up is None or index_down is None:
        print('Last cycle.')
        return upload,download,remainder_cycles,True

    return upload,download,remainder_cycles,False

def ShiftDataframe(df,mm_to_shift,strain_to_shift,force_to_shift,norm_force_to_shift):
    
    df_shift = df.copy()
    df_shift["(mm)"] += mm_to_shift
    df_shift["(N)"] += force_to_shift
    df_shift["(mm/mm)"] += strain_to_shift
    df_shift["(N normalized)"] += norm_force_to_shift

    return df_shift

# Method to shift the data to 0,0 to delete previous unwanted data registration ###
def MoveToZero(df,threshold):
    # Get the starting index after cleaning the unwanted first part
    df_,index = CleaningStarting(df,threshold)
    # Shift the dataframe in the intial part
    df_treated = ShiftToZero(df_)
    
    return df_treated

# Method to shift the data to 0,0 to delete previous and last unwanted data registration of cycle data
def MoveToZeroCycle(upload,download,threshold):
    """Processes upload and download cycle data to align them to a zero starting point, cleaning noise and shifting values accordingly.
    This function performs a series of cleaning and shifting operations on the provided upload and download datasets. It removes noise from the end of the download phase and the start of the upload phase based on a specified threshold. It then aligns the upload phase to start at zero and shifts the download phase relative to the final point of the cleaned upload phase to ensure continuity. Finally, it concatenates the treated upload and download phases into a single DataFrame.
    Parameters
    ----------
    upload : pandas.DataFrame
        The DataFrame containing the upload phase data. Expected columns include "(N)", "(N normalized)", "(mm)", and "(mm/mm)".
    download : pandas.DataFrame
        The DataFrame containing the download phase data. Expected columns include "(N)", "(N normalized)", "(mm)", and "(mm/mm)".
    threshold : float
        The threshold value used for cleaning the starting and ending parts of the data (e.g., noise filtering).
    Returns
    -------
    df_treated : pandas.DataFrame
        A combined DataFrame containing the treated and concatenated upload and download data with reset indices.
    upload_treated : pandas.DataFrame
        The processed upload phase DataFrame, shifted to start at zero.
    download_treated : pandas.DataFrame
        The processed download phase DataFrame, shifted relative to the upload phase.
    final_index_up : int
        The cumulative index indicating where the valid upload phase starts in the original data.
    index_down : int
        The index indicating the cut-off point for the download phase."""
    
    # Clean end
    
    download_cleaned,index_down = CleaningEnding(download,threshold,0.1)

    # Clean start
    
    # Clean elements from upload that are below download after cleaning the ending
    upload_,index_up_cut = CleaningY(download_cleaned,upload,True)
    # Clean starting part of the test
    upload_1,index_up = CleaningStarting(upload_,threshold)  
    download_treated,index_down_cut = CleaningY(upload_1,download_cleaned,False)
    upload_treated = ShiftToZero(upload_1)
    
    final_index_up = index_up_cut+index_up
    index_down = min(index_down,index_down_cut)

    # Shift end
    download_treated["(N)"] -= upload["(N)"].loc[final_index_up]
    download_treated["(N normalized)"] -= upload["(N normalized)"].loc[final_index_up]
    download_treated["(mm)"] -= upload["(mm)"].loc[final_index_up]
    download_treated["(mm/mm)"] -= upload["(mm/mm)"].loc[final_index_up]
    

    # Shift all values of download part considering the shift index of the upload part
    #download_treated.reset_index(drop=True)  # Resetting the index_up to start from 0
      
    """
    print('len upload: ',len(upload),', len upload filter: ',len(upload_treated),'len download: ',len(download),', len download filter: ',len(download_treated))
    print('upload head: ',upload_treated.head(10))
    print('upload tail: ',upload_treated.tail(10))
    print('download head: ',download_treated.head(10))
    print('download tail: ',download_treated.tail(10))
    """

    # Reset indices for download_treated before concatenation
    download_treated = download_treated.reset_index(drop=True)

    # Create phase labels for upload and download
    upload_phase = ['upload'] * len(upload_treated)
    download_phase = ['download'] * len(download_treated)
    
    df_treated = pd.DataFrame({"(mm)": pd.concat([upload_treated, download_treated])["(mm)"].reset_index(drop=True), 
                            "(N)": pd.concat([upload_treated, download_treated])["(N)"].reset_index(drop=True),
                            "(mm/mm)": pd.concat([upload_treated, download_treated])["(mm/mm)"].reset_index(drop=True),
                            "(N normalized)": pd.concat([upload_treated, download_treated])["(N normalized)"].reset_index(drop=True),
                            "cycle": 1,
                            "phase": upload_phase + download_phase})
    
    return df_treated,upload_treated,download_treated,final_index_up,index_down

def FilterWithThreshold(df,column,threshold):
    print(f'Filtering remainder cycles below threshold: {threshold}')
    # Filter rows where Normalized Force is greater than threshold
    df_filtered = df[df[column] > threshold].copy()
    # Reset index to ensure continuity for subsequent processing
    df_filtered.reset_index(drop=True, inplace=True)
    return df_filtered

def ProcessMulticyclesCycle(upload,download,threshold):
    #max_force = upload["(N normalized)"].iloc[-1]

    download_cleaned,_ = CleaningEnding(download,threshold,0.1)
    # Clean elements from upload that are below download after cleaning the ending
    upload_,_ = CleaningY(download_cleaned,upload,True)
    # Clean starting part of the test
    upload_treated,_ = CleaningStarting(upload_,threshold)
    download_treated,_ = CleaningY(upload_treated,download_cleaned,False)
   
    return upload_treated,download_treated

# previous_download hacer que sea una fila
def GetParamsToShift(previous_df_last_row,previous_df_treated_last_row):

    last_mm = previous_df_treated_last_row["(mm)"]
    last_force = previous_df_treated_last_row["(N)"]
    last_strain = previous_df_treated_last_row["(mm/mm)"]
    last_norm_force = previous_df_treated_last_row["(N normalized)"]

    # Get parameters to shift
    mm_to_shift = previous_df_last_row["(mm)"]-last_mm
    strain_to_shift = previous_df_last_row["(mm/mm)"]-last_strain
    force_to_shift = previous_df_last_row["(N)"]-last_force
    norm_force_to_shift = previous_df_last_row["(N normalized)"]-last_norm_force

    return mm_to_shift,force_to_shift,strain_to_shift,norm_force_to_shift

def FilterRemainder(remainder,previous_df_treated_last_row):

    last_mm = previous_df_treated_last_row["(mm)"]
    last_force = previous_df_treated_last_row["(N)"]
    last_strain = previous_df_treated_last_row["(mm/mm)"]
    last_norm_force = previous_df_treated_last_row["(N normalized)"]

    remainder_treated = remainder[
            (remainder["(mm)"] >= last_mm) &
            (remainder["(N)"] >= last_force) &
            (remainder["(mm/mm)"] >= last_strain) &
            (remainder["(N normalized)"] >= last_norm_force)
        ]
    # Delete empty rows if there are any and reset indices
    remainder_treated.dropna(how='all', inplace=True)
    remainder_treated.reset_index(drop=True, inplace=True)

    return remainder_treated

# Method to shift remaining cycles from mulyi cycle
def ProcessRemainingCycles(key,output_folder,plot,df,remainder_cycles_shift,
                           previous_download_treated_last_row,n,results,height):
    if output_folder is not None:
        output_folder_ = os.path.join(output_folder,f'Cycles treatment {key}')
        os.makedirs(output_folder_, exist_ok=True) 
    else:
        output_folder_ = None
    stop = False

    while not stop:
        print('----------------------------')
        print(f'Processing cycle {n}')
        print('----------------------------')
        upload,download,remainder_cycles,stop = GetMultiCycleSections(remainder_cycles_shift)
        print(f'upload length: {len(upload)}')
        print(f'download length: {len(download)}')
        print(f'remainder length: {len(remainder_cycles)}')
        
        upload_treated,download_treated = ProcessMulticyclesCycle(upload,download,0)
        '''
        # Shift upload_treated,download_treated to match the previous cycle
        next_upload_treated_first_row = upload_treated.iloc[0]
        mm_to_shift,force_to_shift,strain_to_shift,norm_force_to_shift = GetParamsToShift(previous_download_treated_last_row,next_upload_treated_first_row)
        upload_treated_shift = ShiftDataframe(upload_treated,mm_to_shift,strain_to_shift,force_to_shift,norm_force_to_shift)
        download_treated_shift = ShiftDataframe(download_treated,mm_to_shift,strain_to_shift,force_to_shift,norm_force_to_shift)
        #remainder_cycles_shift = ShiftDataframe(remainder_cycles,mm_to_shift,strain_to_shift,force_to_shift,norm_force_to_shift)
        '''
        remainder_cycles_shift = remainder_cycles.copy()
        
        # Add cycle and phase columns to upload and download
        upload_treated['cycle'] = n
        upload_treated['phase'] = 'upload'
        download_treated['cycle'] = n
        download_treated['phase'] = 'download'
        
        df = pd.concat([df,upload_treated,download_treated], ignore_index=True) 

        #plotlyPlot(df)
        name1 = f'Sample {key} - MultiCycles Cycle {n} Raw Data'
        name12 = f'Sample {key} - MultiCycles Cycle {n} Process Data'
        name2 = f'Sample {key} - MultiCycles Cycle {n} Process Data Shifted'
        im.doublePlotlyPlot(upload,download,name1,output_folder_,plot)
        im.doublePlotlyPlot(upload_treated,download_treated,name12,output_folder_,plot)
        #im.doublePlotlyPlot(upload_treated_shift,download_treated_shift,name2,output_folder_,plot)

        #previous_download_treated_last_row = download_treated_shift.iloc[-1]
        n += 1
 
    return df 

###################################
### DATA TREATMENT MAIN METHODS ###
###################################

"""
    Method to process the data from breakage test
    
    Parameters:
    - subset: DataFrame with raw test data
    - key: Identifier for the sample
    - start_: Starting index for noise deletion
    - end_: Ending index for noise deletion 
    - output_folder: Path to save plots
    - plot: Boolean to show the plot
    
"""
def ProcessDataBreakage(subset,key,start_,end_,test_type,threshold,
                             output_folder=None,plot=False):
    
    if output_folder is not None:
        output_folder_images = os.path.join(output_folder,test_type)
        os.makedirs(output_folder_images, exist_ok=True)

    # Plot non-treated data
    fig, ax = plt.subplots(figsize=(20, 16)) 
    ax.plot(subset["(mm)"],subset["(N)"],label='Raw Data',color='blue',linewidth=1)
    #Get max dispalcement and max force 
    #max_index = subset["(N)"].idxmax()
    #max_force = subset["(N)"].iloc[max_index]

    # Filter Y data
    subset["(N filtered)"] = savgol_filter(subset["(N)"],15,3)
    # Delete and normalize the region where the extensometer is extracted and therefore, noise is added
    DeleteNoiseRegion(subset,start_,end_,ax)

    # Shift the data to match the (0,0) coordinates
    df_filt = MoveToZero(subset,threshold)

    # Plot treated data
    ax.plot(df_filt['(mm)'], df_filt["(N normalized)"], label='Filtered', color='red', linewidth=1)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), title='Samples')
    ax.set_xlabel('Extension [mm]')
    ax.set_ylabel('Load [N]')
    ax.set_title(f'Data Treatment for Breakage Test - {key}')
    
    if plot:
        plt.show()

    if output_folder is not None:
        name = f'Sample {key} - Breakage Data Treatment Chart'
        im.SaveImages(fig,output_folder_images,name)
   
    df_filt["(N normalized log)"] = df_filt["(N normalized)"].apply(lambda x: np.log(x))

    return df_filt

"""
    Method to process the data from single cycle test
    
    Parameters:
    - subset: DataFrame with raw test data
    - key: Identifier for the sample
    - output_folder: Path to save plots
    - plot: Boolean to show the plot
    - start_: Starting index for noise deletion (Not usually used)
    - end_: Ending index for noise deletion (Not usually used)
    
"""
def ProcessDataSingleCycle(upload,download,key,test_type,threshold,
                           output_folder=None,plot=False,start_=None,end_=None):
    
    if test_type is not None and output_folder is not None:
        output_folder_images = os.path.join(output_folder,test_type)
        os.makedirs(output_folder_images, exist_ok=True)

    elif output_folder is not None:
        output_folder_images = output_folder
        os.makedirs(output_folder_images, exist_ok=True)
    else:
        output_folder_images = None
    
    fig, ax = plt.subplots(figsize=(20, 16)) 
    ax.plot(upload["(mm)"],upload["(N)"],label='Raw Data',color='blue',linewidth=1)
    ax.plot(download["(mm)"],download["(N)"],label='Raw Data',color='blue',linewidth=1)

    #max_force = upload["(N normalized)"].iloc[-1]

    # NON APPLICABLE --> Delete and normalize the region where the extensometer is extracted and therefore, noise is added
    if start_ is not None:
        DeleteNoiseRegion(upload,start_,end_,ax)

    # Shift the data to match the (0,0) coordinates
    df_filt,upload_treated,download_treated,index_up,index_down = MoveToZeroCycle(upload,download,threshold)

    # Plot treated data
    ax.plot(df_filt['(mm)'], df_filt["(N normalized)"], label='Filtered', color='red', linewidth=1)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), title='Samples')
    ax.set_xlabel('Extension [mm]')
    ax.set_ylabel('Load [N]')
    ax.set_title(f'Data Treatment for Single Cycle Test - {key}')

    im.doublePlotlyPlot(upload,download,f'Sample {key} - Single Cycle Raw Data',output_folder_images,True)
    im.doublePlotlyPlot(upload_treated,download_treated,f'Sample {key} - Single Cycle Processed Data',output_folder_images,True)
    
    if plot:
        plt.show()

    if output_folder is not None:
        name = f'Sample {key} - Single Cycle Data Treatment Chart'
        im.SaveImages(fig,output_folder_images,name)

    df_filt["(N normalized log)"] = df_filt["(N normalized)"].apply(lambda x: np.log(x))

    return df_filt,upload_treated,download_treated,index_up,index_down 

"""
    Method to process the data from multi cycles test
    
    Parameters:
    - subset: DataFrame with raw test data
    - key: Identifier for the sample
    - output_folder: Path to save plots
    - plot: Boolean to show the plot
    - start_: Starting index for noise deletion (Not usually used)
    - end_: Ending index for noise deletion (Not usually used)
    
"""   
def ProcessDataMultiCycles(subset,key,test_type,threshold,results,height,
                           output_folder=None,plot=False,start_=None,end_=None):
    
    if output_folder is not None:
        output_folder_images = os.path.join(output_folder,test_type)
        os.makedirs(output_folder_images, exist_ok=True)
    else:
        output_folder_images = None
    # Plot non-treated data
    fig, ax1 = plt.subplots(figsize=(20, 16))
    ax1.plot(subset["(mm)"],subset["(N)"],label='Raw Data',color='blue',linewidth=1)
    ax1.set_xlabel('Extension [mm]')
    ax1.set_ylabel('Load [N]')
    ax1.set_title(f'Raw Data - {key}')
    ax1.legend(loc='upper right')

    df_filt = pd.DataFrame()

    subset["(N normalized)"] = savgol_filter(subset["(N)"],15,3)

    subset = FilterWithThreshold(subset,"(N normalized)",threshold)
    subset = CleaningDisp(subset,100)
    upload,download,remainder_cycles,_ = GetMultiCycleSections(subset)
    
    print('----------------------------')
    print(f'Processing cycle 1')
    print('----------------------------')
    df_treated_first_cycle,upload_treated_first_cycle,download_treated_first_cycle,final_index_up,index_down = ProcessDataSingleCycle(upload,download,key,'Cycle',0,
                           output_folder,plot,start_,end_)
    
    # Add first cycle to the final dataframe
    df_filt = pd.concat([df_filt,df_treated_first_cycle], ignore_index=True)
    #im.plotlyPlot(df_filt)
    print(df_filt.tail(10))

    """
    last_row_download = download.loc[index_down]
    last_row_download_treated_first_cycle = download_treated_first_cycle.iloc[-1]
    mm_to_shift,force_to_shift,strain_to_shift,norm_force_to_shift = GetParamsToShift(last_row_download,last_row_download_treated_first_cycle)
    #remainder_cycles_cutted = FilterRemainder(remainder_cycles,last_row_download_treated_first_cycle)
    remainder_cycles_shift = ShiftDataframe(remainder_cycles,mm_to_shift,strain_to_shift,force_to_shift,norm_force_to_shift)
    """
    # Shift remainder cycles with the shifting to  (0,0) of the first cycle to match the end of the first cycle
    last_row_download_treated_first_cycle = download_treated_first_cycle.iloc[-1]
    remainder_cycles["(N)"] -= upload["(N)"].loc[final_index_up]
    remainder_cycles["(N normalized)"] -= upload["(N normalized)"].loc[final_index_up]
    remainder_cycles["(mm)"] -= upload["(mm)"].loc[final_index_up]
    remainder_cycles["(mm/mm)"] -= upload["(mm/mm)"].loc[final_index_up]
    """
    print('---------------------------')
    print(f'last_download_row: {last_row_download}')
    print(f'last_download_row_treated: {last_row_download_treated_first_cycle}')
    print(f'mm_to_shift: {mm_to_shift}')
    print(f'force_to_shift: {force_to_shift}')
    print(f'strain_to_shift: {strain_to_shift}')
    print(f'norm_force_to_shift: {norm_force_to_shift}')
    print('---------------------------')
    """
    n=2
    df_filt = ProcessRemainingCycles(key,output_folder_images,plot,df_filt,remainder_cycles,
                                     last_row_download_treated_first_cycle,n,results,height)
    
    # Plot treated data
    fig2, ax2 = plt.subplots(figsize=(20, 16))
    ax2.plot(df_filt['(mm/mm)'], df_filt["(N normalized)"], label='Filtered', color='red', linewidth=1)
    ax2.set_xlabel('Extension [mm/mm]')
    ax2.set_ylabel('Load [N]')
    ax2.set_title(f'Treated Data for Multi Cycles Test - {key}')
    ax2.legend(loc='upper right')
    im.plotlyPlot(df_filt,f'Sample {key} - Multi Cycles Treated Data',output_folder_images,True)

    #doublePlotlyPlot(df_filt,remainder_cycles_shift)
    #plotlyPlot(subset)

    if plot:
        plt.show()

    if output_folder is not None:
        name = f'Sample {key} - MultiCycles Raw Data Chart'
        im.SaveImages(fig,output_folder_images,name)
        name = f'Sample {key} - MultiCycles Data Treatment Chart'
        im.SaveImages(fig2,output_folder_images,name)

    df_filt["(N normalized log)"] = df_filt["(N normalized)"].apply(lambda x: np.log(x))
    df_treated_first_cycle["(N normalized log)"] = df_treated_first_cycle["(N normalized)"].apply(lambda x: np.log(x))

    return df_filt,[df_treated_first_cycle,upload_treated_first_cycle,download_treated_first_cycle]

##############
### OTHERS ###
##############
# Method to order the files based on -#
def extract_number(filename):
    # Search for the number after the "#" character
    match = re.search(r'#(\d+)', filename)
    return int(match.group(1)) if match else float('inf')

# Method to order the files based on -# if there is more that one number
def extract_primary_secondary_numbers(filename):
    """
    Extract primary and secondary numbers from the filename.
    The primary number is the first digit after "#".
    The secondary number is everything after the first digit.
    """
    match = re.search(r'#(\d+)_', filename)
    if match:
        full_number = match.group(1)  # Extract the full number after '#'
        primary_number = int(full_number[0])  # First digit as primary
        secondary_number = int(full_number[1:]) if len(full_number) > 1 else 0  # Remaining digits as secondary
        return primary_number, secondary_number
    return float('inf'), float('inf')

# Method to get the csv from the treated dataframe
def SaveCSVFile(df_treated,key,output_folder,test_type):
    desired_columns_treated = ["(mm)", "(mm/mm)","(N normalized)","(N normalized log)"]
    all_columns_list_treated = df_treated.columns.values.tolist()
    sublist_treated = [x for x in all_columns_list_treated if x in desired_columns_treated]
    subset_treated = df_treated[sublist_treated]
    output_folder_csvs = os.path.join(os.path.join(output_folder,'csvs'),test_type)
    os.makedirs(output_folder_csvs, exist_ok=True)
    subset_treated.to_csv(os.path.join(output_folder_csvs,f"{key}-results.csv"),index=False)

"""
Save the results from the processing in an excel file
"""
def SaveResultsToExcel(results,excel_path):
    
    # Define static values of the row
    base_row = {
        "Type": results.get("Type", None),
        "Sample": results.get("Sample", None),
        "Test type": results.get("Test type", None),
        "Measured height": results.get("height measured", None),
        "Height (distance between plates)": results.get("height plates", None),
        "recoveries(%)": str(results.get("recoveries(%)", [])),
        "deformations(%)": str(results.get("deformations(%)", [])),
        "max_force (N)": results.get("max_force (N)", None),
        "yield_strength (N/mm2)": results.get("yield_strength (N/mm2)", None),
        "UTS (N/mm2)": results.get("UTS (N/mm2)", None),
        "Energy Absorption per volume (N/mm2)": results.get("Energy Absorption per volume (N/mm2)", None),
        "Total Energy Absorption (N*m)": results.get("Total Energy Absorption (N*m)", None),
    }

    # Define dynamic values of the row
    n = 1
    stiffness_key = f"stiffness {n} (N/mm)"
    while stiffness_key in results:
        base_row[f"stiffness {n} (N/mm)"] = results[stiffness_key]
        base_row[f"elastic_modulus {n} (N/mm2)"] = results.get(f"elastic_modulus {n} (N/mm2)", None)
        base_row[f"deformation EM region {n} (%)"] = results.get(f"deformation EM region {n} (%)", None)
        n += 1
        stiffness_key = f"stiffness {n} (N/mm)"

    # Verify if the Excel file exist
    if os.path.exists(excel_path):
        df = pd.read_excel(excel_path)
        existing_columns = df.columns
        for column in base_row.keys():
            if column not in existing_columns:
                df[column] = None

        # Verify if a row with name "Sample" already exist
        if base_row["Sample"] in df["Sample"].values:
            # Update  existing row
            df.loc[df["Sample"] == base_row["Sample"], :] = pd.DataFrame([base_row])
            message = "Results updated"
        else:
            # Add new row
            new_row = pd.DataFrame([base_row])
            df = pd.concat([df, new_row], ignore_index=True)
            message = "Results saved"
    else:
        # Create new Dataframe with first line
        df = pd.DataFrame([base_row])
        message = "Results saved"

    # Save file
    df.to_excel(excel_path, index=False)

    print(message)

"""
Save the config params in a json file
"""
def SaveConfigParamsToJSON(key,start,end,em_start,em_end,threshold,equivalent_area,lateral,diameters,json_path):

    # Estructura de los datos a guardar
    data = {
        key: {
            "lateral": lateral,
            "diameters": diameters,
            "test_data": {
                "start": start,
                "end": end,
                "em_starts": em_start,
                "em_ends": em_end,
                "threshold": threshold,
                "equivalent_area": equivalent_area
            }
        }
    }

    # Verifica si el archivo JSON ya existe
    if os.path.exists(json_path):
        # Carga el archivo existente
        with open(json_path, 'r') as file:
            existing_data = json.load(file)
    else:
        # Crea un nuevo diccionario si el archivo no existe
        existing_data = {}

    # Verifica si la clave ya existe en los datos existentes
    if key in existing_data:
        message = "Config params updated"
    else:
        message = "Config params saved"

    # Sustituye la clave existente o añade una nueva
    existing_data[key] = data[key]

    # Guarda los datos actualizados en el archivo JSON
    with open(json_path, 'w') as file:
        json.dump(existing_data, file, indent=4)

    # Imprimir mensaje de confirmación
    print(message)