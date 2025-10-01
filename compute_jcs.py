""" 
  compute_jcs.py

  Usage: python compute_jcs.py <scs_dir> <subject_id> <wbct_to_xct_mc1_tfm> <wbct_to_xct_trp_tfm>

  Writes to output files: outputs/transformed_<motion>/volumes/<bone>_cs_tfm_<subject_id>_<volume>.csv
  where <motion> is one of ['abad', 'key', 'opp'], bone is one of ['mc1', "trp"]

  Intermediate coordinate systems csvs are also written to outputs

  Last Modified: Sept 2025, Erica Baldesarra

  Note: the code relies on the folder structure of the DYNACT2/models directory in the 
        Manske Lab network drive. If this changes, appropriate code changes will need to follow for this
        code to work.
  This code is designed to work on either Windows or MacOS systems.
"""

#example usage (MacOS):
""" python compute_jcs.py "outputs/cs_result_csvs" 200 "/Volumes/ManskeLab/DYNACT2/models/DYNACT2_200/DYNACT2_200_HRpQCT/stack_reg_output/DYNACT2_200_MC1_WBCT_TO_XCT_REG.tfm" "/Volumes/ManskeLab/DYNACT2/models/DYNACT2_200/DYNACT2_200_HRpQCT/stack_reg_output/DYNACT2_200_TRP_WBCT_TO_XCT_REG.tfm"
"""

import argparse
import os
import platform
import SimpleITK as sitk
import numpy as np
import pandas as pd
import pyvista as pv
from tmc_jcs import sitk_to_pyvista_surface, save_coordinate_system_to_csv
from visualize_bone import plot_bone

""" plots bone and coordinate systems in 3D using pyvista"""
# todo: can use from other module (visualize_bone))
def visualize_jcs(bone_mask_path, joint_surface_path, saddle, x_axis, y_axis, z_axis):
  bone_image = sitk.ReadImage(bone_mask_path)

  bone_surf = sitk_to_pyvista_surface(bone_image)
  plotter = pv.Plotter()
  #plotter.add_mesh(joint_mesh, color="yellow", opacity=0.4, label="Joint Surface")
  plotter.add_mesh(bone_surf, color="white", opacity=0.3, label="Bone Surface")
  plotter.add_mesh(
      pv.Sphere(radius=0.5, center=saddle), color="red", label="Saddle Point"
  )
  plotter.add_mesh(
      pv.Arrow(start=saddle, direction=x_axis, scale=5.0),
      color="orange",
      label="X",
  )
  plotter.add_mesh(
      pv.Arrow(start=saddle, direction=y_axis, scale=5.0),
      color="purple",
      label="Y",
  )
  plotter.add_mesh(
      pv.Arrow(start=saddle, direction=z_axis, scale=5.0),
      color="green",
      label="Z",
  )
  plotter.add_legend()
  plotter.show()


"""
  Transforms a set of coordinate system points using a given transform.
  scs: [[saddle] [x_axis] [y_axis] [z_axis]]
  inverse: if True, applies the inverse of the transform

  Returns: transformed scs
"""
def transform_scs(transform_path, scs, inverse=False):
  # work with copies of data to keep original scs unchanged, or in case of pre-processing needs
  tfm_scs = np.copy(scs)

  transform = sitk.ReadTransform(transform_path)
  if inverse:
    transform.SetInverse()

  #transform saddle point
  tfm_scs_int = np.copy(tfm_scs)
  tfm_scs_int[0] = np.array(transform.TransformPoint(tfm_scs[0]))

  #transform axes as vectors
  tfm_scs_int[1] = transform.TransformVector(tfm_scs[1], tfm_scs_int[0])
  tfm_scs_int[2] = transform.TransformVector(tfm_scs[2], tfm_scs_int[0])
  tfm_scs_int[3] = transform.TransformVector(tfm_scs[3], tfm_scs_int[0])

  # create copy for output (todo: remove extra copy, used previously for postprocessing)
  tfm_scs_final = np.copy(tfm_scs_int)

  print(f"DEBUG: saddle after tfm: {tfm_scs_final[0]}")

  return tfm_scs_final

""" Transforms the coordinate systems to the first fram of the specified motion

    motion: str, one of ['abad', 'key', 'opp']
    mc1_scs: [[saddle] [x_axis] [y_axis] [z_axis]]
    trp_scs: [[saddle] [x_axis] [y_axis] [z_axis]]

    prints to output folder in current directory
"""
#todo: split into function to setup and save scs, take filepaths as params
def transform_to_motion(motion: str, mc1_scs, trp_scs) -> None:
   # transform to dynact frame 1 
  manskelab_dir = ''
  if platform.system() == 'Windows': 
    manskelab_dir = "Y:/DYNACT2/models"
  elif platform.system() == "Darwin":
    manskelab_dir = "/Volumes/ManskeLab/DYNACT2/models"
  
  wbct_to_motion_mc1_tfm = os.path.join(manskelab_dir, f"DYNACT2_{args.subject_id}/DYNACT2_{args.subject_id}_WBCT/DYNACT2_{args.subject_id}_MC1_WBCT_TO_{motion.upper()}_REG.tfm")
  wbct_to_motion_trp_tfm = os.path.join(manskelab_dir, f"DYNACT2_{args.subject_id}/DYNACT2_{args.subject_id}_WBCT/DYNACT2_{args.subject_id}_TRP_WBCT_TO_{motion.upper()}_REG.tfm")

  mc1_scs_motion = transform_scs(wbct_to_motion_mc1_tfm, mc1_scs, True)
  trp_scs_motion = transform_scs(wbct_to_motion_trp_tfm, trp_scs, True)

  mc1_to_motion_cs_path = f"outputs/transformed_{motion.lower()}/mc1_cs_tfm_{args.subject_id}.csv"
  trp_to_motion_cs_path = f"outputs/transformed_{motion.lower()}/trp_cs_tfm_{args.subject_id}.csv"

  save_coordinate_system_to_csv(mc1_to_motion_cs_path, mc1_scs_motion[0], mc1_scs_motion[1], mc1_scs_motion[2], mc1_scs_motion[3])
  save_coordinate_system_to_csv(trp_to_motion_cs_path, trp_scs_motion[0], trp_scs_motion[1], trp_scs_motion[2], trp_scs_motion[3])

  for frame in range(2, 61):
    motion_to_volume_mc1_tfm = os.path.join(manskelab_dir, f"DYNACT2_{args.subject_id}/DYNACT2_{args.subject_id}_{motion.upper()}/REGISTRATION/FinalTFMs/VOLUME_1_TO_{frame}_MC1_REG.tfm")
    motion_to_volume_trp_tfm = os.path.join(manskelab_dir, f"DYNACT2_{args.subject_id}/DYNACT2_{args.subject_id}_{motion.upper()}/REGISTRATION/FinalTFMs/VOLUME_1_TO_{frame}_TRP_REG.tfm")

    mc1_scs_volume = transform_scs(motion_to_volume_mc1_tfm, mc1_scs_motion, True)
    trp_scs_volume = transform_scs(motion_to_volume_trp_tfm, trp_scs_motion, True)

    mc1_to_volume_cs_path = f"outputs/transformed_{motion.lower()}/volumes/mc1_cs_tfm_{args.subject_id}_{frame}.csv"
    trp_to_volume_cs_path = f"outputs/transformed_{motion.lower()}/volumes/trp_cs_tfm_{args.subject_id}_{frame}.csv"

    save_coordinate_system_to_csv(mc1_to_volume_cs_path, mc1_scs_volume[0], mc1_scs_volume[1], mc1_scs_volume[2], mc1_scs_volume[3])
    save_coordinate_system_to_csv(trp_to_volume_cs_path, trp_scs_volume[0], trp_scs_volume[1], trp_scs_volume[2], trp_scs_volume[3])

  return

def main(args):
  # 1 transform to wbct
  mc1_scs_path = os.path.join(args.scs_dir, f"mc1_coordinate_system_{args.subject_id}.csv")
  trp_scs_path = os.path.join(args.scs_dir, f"trp_coordinate_system_{args.subject_id}.csv")

  with open(mc1_scs_path, 'r') as f:
    mc1_scs = pd.read_csv(f, usecols = [1, 2, 3]).values
  
  with open(trp_scs_path, 'r') as f:
    trp_scs = pd.read_csv(f,  usecols = [1, 2, 3]).values

  # do not use inverse here, tfm from fixed to moving (xct to wbct)
  mc1_scs_wbct = transform_scs(args.wbct_to_xct_mc1, mc1_scs, False)
  trp_scs_wbct = transform_scs(args.wbct_to_xct_trp, trp_scs, False)

  mc1_to_wbct_cs_path = f"outputs/transformed_wbct/mc1_cs_tfm_{args.subject_id}.csv"
  trp_to_wbct_cs_path = f"outputs/transformed_wbct/trp_cs_tfm_{args.subject_id}.csv"

  save_coordinate_system_to_csv(mc1_to_wbct_cs_path, mc1_scs_wbct[0], mc1_scs_wbct[1], mc1_scs_wbct[2], mc1_scs_wbct[3])
  save_coordinate_system_to_csv(trp_to_wbct_cs_path, trp_scs_wbct[0], trp_scs_wbct[1], trp_scs_wbct[2], trp_scs_wbct[3])

  for motion in ['abad', 'key', 'opp']:
    transform_to_motion(motion, mc1_scs_wbct, trp_scs_wbct)

  # visualize
  #visualize_jcs(args.mc1_bone, args.mc1_surface, mc1_scs[0], mc1_scs[1], mc1_scs[2], mc1_scs[3])
  #visualize_jcs(args.trp_bone, args.trp_surface, trp_scs[0], trp_scs[1], trp_scs[2], trp_scs[3])

  exit(0)

if __name__ == "__main__":
  parser = argparse.ArgumentParser(
      description="Compute and export joint coordinate systems for MC1 and TRP based on Halilaj, et al. 2013."
  )
  parser.add_argument("scs_dir", help="Path to scs directory")
  parser.add_argument("subject_id", help="Subject ID")
  # todo: can change from argument to inline, as long as consistent folder structure
  parser.add_argument("wbct_to_xct_mc1", help="Path to wbct to xct mc1 transform")
  parser.add_argument("wbct_to_xct_trp", help="Path to wbct to xct trp transform", )
  #parser.add_argument("mc1_bone")
  #parser.add_argument("mc1_surface")
  #parser.add_argument("trp_bone")
  #parser.add_argument("trp_surface")
  #parser.add_argument("output_dir", help="Path to output directory", default="outputs/wbct_jcs", nargs='?')
  
  args = parser.parse_args()

  #debug statements for image information
  """print(sitk.ReadImage("Y:/DYNACT2/models/DYNACT2_200/DYNACT2_200_HRpQCT/stack_reg_output/FULL_IMAGE_MC1_MASK.nii").GetDirection())
  print(sitk.ReadImage(args.mc1_bone).GetDirection())

  print(sitk.ReadImage("Y:/DYNACT2/models/DYNACT2_200/DYNACT2_200_HRpQCT/stack_reg_output/FULL_IMAGE_MC1_MASK.nii").GetSpacing())
  print(sitk.ReadImage(args.mc1_bone).GetSpacing())

  print(sitk.ReadImage("Y:/DYNACT2/models/DYNACT2_200/DYNACT2_200_HRpQCT/stack_reg_output/FULL_IMAGE_MC1_MASK.nii").GetOrigin())
  print(sitk.ReadImage(args.mc1_bone).GetOrigin())"""


  main(args)

