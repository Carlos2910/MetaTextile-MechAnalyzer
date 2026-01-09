import matplotlib.pyplot as plt
import seaborn as sn
import plotly.graph_objects as go

import re
import os
import pandas as pd

#############################
### IMAGE PLOTING METHODS ###
#############################

"""
    Save images in Report folder 

    Parameters:
    - fig: figure
    - output_folder: .../output
    - name: name og the image
"""
def SaveImages(fig,output_folder,name):
    # Save in Report images folder
    fig.savefig(os.path.join(output_folder,name), dpi=300, bbox_inches='tight')

"""
    Method to combine all previous recorded curves in one image

    Parameters:
    - dfs: array with all dictionaries of all data
    - output_folder: .../output
    - local_output_folder: .../output/type_name
    - folder_name: XXX on  "data-XXX"
    - type_name: last part of dir local_output_folder
"""
def GetCombinedCurvesImages(dfs,output_folder,test_type,log=True,plot=False):

    output_folder_images = os.path.join(os.path.join(output_folder,'images'),'Combined')
    folder_name = re.search(r"data-(.*?)/output", output_folder).group(1) if re.search(r"data-(.*?)/output", output_folder) else None

    # Concatenate all DataFrames into a single DataFrame
    all_data = pd.concat([data['df'] for data in dfs.values()], keys=dfs.keys())
    all_data_reset = all_data.reset_index()
    print('--------------------------------')
    print(f'Ploting {folder_name} {test_type}')
    print('--------------------------------')

    fig1, ax1 = plt.subplots(figsize=(20, 16)) 
    #ax1 = sn.lineplot(x='(mm)', y='(N normalized)', hue='level_0', data=all_data.reset_index(), palette='Set1',linewidth=1)
    # Use Matplotlib for the line plot
    for sample, data in all_data_reset.groupby('level_0'):
        ax1.plot(data['(mm)'], data["(N normalized)"], label=f'{sample}', linewidth=1)
    
    ax1.legend(loc='center left', bbox_to_anchor=(1, 0.5), title='Samples')
    ax1.set_title(f'{folder_name} {test_type} tests')
    ax1.set_xlabel('Extension [mm]')
    ax1.set_ylabel('Load [N]')

    name = f'Chart {folder_name} {test_type} tests'
    SaveImages(fig1,output_folder,name)

    if log:
        fig2, ax2 = plt.subplots(figsize=(20, 16)) 
        for sample, data in all_data_reset.groupby('level_0'):
            ax2.plot(data['(mm)'], data["(N normalized)"], label=f'{sample}', linewidth=1)
    
        ax2.legend(loc='center left', bbox_to_anchor=(1, 0.5), title='Samples')
        ax2.set_title(f'{folder_name} {test_type} Cycle Compression test - Logaritmic scale')
        ax2.set_xlabel('Extension [mm]')
        ax2.set_ylabel('Load [N]')

        name2 = f'Chart {folder_name} {test_type} log tests'
        SaveImages(fig2,output_folder,name2)
        
    
    # Show the plot
    if plot:
        plt.show()

"""
"""

def plotlyPlot(df,name=None,output_folder=None,plot=None):
    final_X = df['(mm)']
    final_Y = df["(N normalized)"]
    # Create a scatter plot
    fig = go.Figure(data=go.Scatter(x=final_X, y=final_Y, mode='markers'))

    # Update layout
    fig.update_layout(
        title='Interactive Plot',
        xaxis_title='X',
        yaxis_title='Y'
    )

    # Add hover text
    hover_text = [f'X: {x_i:.5f}, Y: {y_i:.5f}' for x_i, y_i in zip(final_X, final_Y)]
    fig.update_traces(text=hover_text, hoverinfo='text')

    # Show the plot
    if plot:
        fig.show()

    # Save the plot if output_folder and name is provided
    if output_folder is not None and name is not None:
        # Save as an HTML file
        html_path = output_folder if output_folder.endswith('.html') else f"{os.path.join(output_folder,name)}.html"
        fig.write_html(html_path)


def doublePlotlyPlot(up,down,name=None,output_folder=None,plot=None):
    # Create a scatter plot for upload data
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=up["(mm)"], 
        y=up["(N normalized)"], 
        mode='markers', 
        name='Upload Data',
        marker=dict(color='blue')
    ))

    # Create a scatter plot for download data
    fig.add_trace(go.Scatter(
        x=down["(mm)"], 
        y=down["(N normalized)"], 
        mode='markers', 
        name='Download Data',
        marker=dict(color='red')
    ))

    # Update layout
    fig.update_layout(
        title=name,
        xaxis_title='X',
        yaxis_title='Y'
    )

    # Add hover text for upload data
    hover_text_upload = [f'X: {x_i:.5f}, Y: {y_i:.5f}' for x_i, y_i in zip(up["(mm)"], up["(N normalized)"])]
    fig.update_traces(selector=dict(name='Upload Data'), text=hover_text_upload, hoverinfo='text')

    # Add hover text for download data
    hover_text_download = [f'X: {x_i:.5f}, Y: {y_i:.5f}' for x_i, y_i in zip(down["(mm)"], down["(N normalized)"])]
    fig.update_traces(selector=dict(name='Download Data'), text=hover_text_download, hoverinfo='text')

    if plot:
        fig.show()

    # Save the plot if output_path is provided
    if output_folder is not None and name is not None:
        # Save as an HTML file
        html_path = output_folder if output_folder.endswith('.html') else f"{os.path.join(output_folder,name)}.html"
        fig.write_html(html_path)