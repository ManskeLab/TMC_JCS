"""
Plot joint angles per motion type and per manually found ROMs
"""
from utils import plot_angles, plot_ROMs, movement_types
import matplotlib.pyplot as plt
import argparse
import pandas as pd
import os

if __name__ == "__main__":
  parser = argparse.ArgumentParser(
                    prog='Plot angles')
  parser.add_argument('subject', type=int, help='Subject ID num')
  parser.add_argument('useable_frames_fp', type=str, help='File path to folder with useable frames data')
  parser.add_argument('angle_dir', type=str, help="path to angle dir")
  parser.add_argument('--output_dir', type=str, help="path to output dir", default=os.path.join(os.path.curdir, 'outputs', 'angle_plots'))

  args = parser.parse_args()
  subject_id = int(args.subject)
  useable_frames = pd.read_excel(args.useable_frames_fp)

  angle_dirs = ['FlexExt', 'AbAd', 'Rot']

  for movement in movement_types:
    fig, axs = plt.subplots(1, 3)
    angle_data_fp = os.path.join(args.angle_dir, f"{subject_id}_{movement.lower()}_angles_deg.csv")
    angle_data = pd.read_csv(angle_data_fp)
    #print(f"DEBUG: {angle_data}")
    for index, angle_dir in enumerate(angle_dirs):
      angles = angle_data[angle_dir].values
      plot_angles(axs[index], angles, angle_dir)
    fig.tight_layout()
    fig.set_figwidth(12)
    plt.subplots_adjust(wspace=0.3)
    outfile = os.path.join(args.output_dir, f"{subject_id}_angle_plot_{movement.lower()}")
    fig.savefig(outfile)
    #plt.show()



