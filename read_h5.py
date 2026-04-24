import h5py

path = "test_project/h5_out/train.h5"
with h5py.File(path, "r") as f:
    def walk(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(f"[DATASET] {name}  shape={obj.shape}  dtype={obj.dtype}")
        else:
            print(f"[GROUP ] {name}")
    f.visititems(walk)