import mrcfile

path = "mrcdata/BioTISR_F-actin/Cell_001/SIM_gt.mrc"

with mrcfile.open(path, permissive=True) as mrc:
    # header 里真实尺寸
    nx, ny, nz = int(mrc.header.nx), int(mrc.header.ny), int(mrc.header.nz)
    mode = int(mrc.header.mode)
    print("header nx,ny,nz =", nx, ny, nz, "mode =", mode)

    # 读出来的数组形状（注意顺序通常是 (nz, ny, nx)）
    data = mrc.data
    print("numpy shape =", data.shape, "dtype =", data.dtype)

    # voxel size（像素物理尺寸），有些文件可能没有
    try:
        vs = mrc.voxel_size
        print("voxel_size (x,y,z) =", vs.x, vs.y, vs.z)
    except Exception:
        pass