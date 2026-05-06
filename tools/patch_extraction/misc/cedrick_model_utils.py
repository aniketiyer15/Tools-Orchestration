import numpy as np
import torch
import sklearn.feature_extraction.image
import matplotlib
from torch.utils.data import Dataset, DataLoader
from albumentations.pytorch import ToTensorV2
from torch import autocast
from numba import njit, prange
import torch.nn.functional as F
import torch
from numbers import Integral, Number, Real
from openslide import open_slide, deepzoom
from PIL import ImageStat, Image

def _extract_patches_torch(arr, patch_shape=(3,256,256), extraction_step=128):
	arr_ndim = arr.ndim
	extraction_step = tuple([extraction_step] * arr_ndim)
	patch_strides = arr.stride()
	slices = tuple(slice(None, None, st) for st in extraction_step)
	indexing_strides = arr[slices].stride()
	patch_indices_shape = (
		(torch.tensor(arr.shape) - torch.tensor(patch_shape)) // torch.tensor(extraction_step)
	) + 1
	shape = tuple(list(patch_indices_shape) + list(patch_shape))
	strides = tuple(list(indexing_strides) + list(patch_strides))
	patches = torch.as_strided(arr, size=shape, stride=strides)
	return patches


def divide_batch(l, n):
	for i in range(0, l.shape[0], n):
		yield l[i:i + n,::]



def classify_unet_slow(io, model, device, n_classes=2, batch_size = 64, patch_size = 256, num_workers=8):
	model.eval()
	io_shape_orig = np.array(io.shape)
	stride_size = patch_size//2
	#add half the stride as padding around the image, so that we can crop it away later
	io = np.pad(io, [(stride_size//2, stride_size//2), (stride_size//2, stride_size//2), (0, 0)], mode="reflect")
	io_shape_wpad = np.array(io.shape)
	#pad to match an exact multiple of unet patch size, otherwise last row/column are lost
	npad0 = int(np.ceil(io_shape_wpad[0] / patch_size) * patch_size - io_shape_wpad[0])
	npad1 = int(np.ceil(io_shape_wpad[1] / patch_size) * patch_size - io_shape_wpad[1])
	io = np.pad(io, [(0, npad0), (0, npad1), (0, 0)], mode="constant")
	arr_out = sklearn.feature_extraction.image._extract_patches(io,(patch_size,patch_size,3),stride_size)
	arr_out_shape = arr_out.shape
	arr_out = arr_out.reshape(-1,patch_size,patch_size,3)
	output = np.zeros((0,n_classes,patch_size,patch_size))
	for batch_arr in divide_batch(arr_out,batch_size):
		arr_out_gpu = torch.from_numpy(batch_arr.transpose(0, 3, 1, 2) / 255).type('torch.FloatTensor').to(device)
		with torch.no_grad():
			output_batch = model(arr_out_gpu)
			# --- pull from GPU and append to rest of output
			output_batch = output_batch.cpu().numpy()
		output = np.append(output,output_batch,axis=0)
	output = output.transpose((0, 2, 3, 1))

	#turn from a single list into a matrix of tiles
	output = output.reshape(arr_out_shape[0],arr_out_shape[1],patch_size,patch_size,output.shape[3])
	#remove the padding from each tile, we only keep the center
	output=output[:,:,stride_size//2:-stride_size//2,stride_size//2:-stride_size//2,:]
	output=np.concatenate(np.concatenate(output,1),1)
	#incase there was extra padding to get a multiple of patch size, remove that as well
	output = output[0:io_shape_orig[0], 0:io_shape_orig[1], :] #remove paddind, crop back

	return output.argmax(axis=2) * (256 / (output.shape[-1] - 1) - 1)


# def collate_gpu_batch(gpu_dataset, batch_size):
#     patch_size = gpu_dataset.patch_size
#     for i in range(0, len(gpu_dataset), batch_size):
#         n = min(len(gpu_dataset) - (i), batch_size)
#         batch = torch.zeros((n, 3, patch_size, patch_size))
#         coords = np.zeros((n, 2))
#         for j in range(0, n):
#             # populate
#             img, coords_ = gpu_dataset[i+j]
#             batch[j,...] = img
#             coords[j,:] = coords_
#         yield batch, coords


class PatchDataset(Dataset):
	def __init__(self, io, patch_size=256, stride_size=128):
		"data set is output of sklearn extract_patches"
		self.data_set  = sklearn.feature_extraction.image._extract_patches(io, (patch_size,patch_size,3),stride_size)
		self.data_len = self.data_set.shape[0]*self.data_set.shape[1]
		self.shape = (self.data_set.shape[0], self.data_set.shape[1])
		self.patchsize = patch_size
		self.stride_size = stride_size
	def __len__(self):
		return self.data_len

	def __getitem__(self, idx):
		i = np.unravel_index(indices=idx, shape=self.shape)
		coords = np.array([i[0]*self.stride_size, i[1]*self.stride_size])
		return ToTensorV2()(image=self.data_set[i].squeeze())['image']/255, coords

class PatchDatasetGPU(Dataset):
	def __init__(self, io, patch_size=256, stride_size=128):
		self.data_set  = _extract_patches_torch(io, (3, patch_size,patch_size),stride_size).squeeze()
		self.stride_size = stride_size
		self.patch_size = patch_size
		self.ncols = (self.data_set.shape[1])   # as patch size is larger than stride, last stride cannot give back a patch!
		self.nrows = (self.data_set.shape[0])
		self.data_len = self.nrows*self.ncols

	def __len__(self):
		return self.data_len

	def __getitem__(self, idx):
		r = idx // self.ncols
		c = idx % self.ncols
		coords = np.array([r*self.stride_size, c*self.stride_size])
		return self.data_set[r,c,:,:], coords


@njit(parallel=True)
def populate(output, output_batch, coords, stride_size):
	for idx in prange(output_batch.shape[0]): # range(output_batch.shape[0]):
		r,c  = coords[idx, 0],  coords[idx, 1]
		output[r:r+stride_size,c:c+stride_size] = output_batch[idx,:,:,:]
	return output

def classify_unet_gpu(io, model, device, n_classes=3, batch_size = 64, patch_size = 256, num_workers=0, class_output = 'color'):
	model.eval()
	io = io.to(device)#, non_blocking = True)

	io = io.transpose(0,2)/255
	io_shape_orig = io.shape
	stride_size = patch_size//2
	#add half the stride as padding around the image, so that we can crop it away later
	io = F.pad(io, (stride_size//2, stride_size//2, stride_size//2, stride_size//2), mode='reflect')

	io_shape_wpad = io.shape
	#pad to match an exact multiple of unet patch size, otherwise last row/column are lost
	npad0 = int(np.ceil(io_shape_wpad[1] / patch_size) * patch_size - io_shape_wpad[1])
	npad1 = int(np.ceil(io_shape_wpad[2] / patch_size) * patch_size - io_shape_wpad[2])

	io = F.pad(io,(0, npad0, 0, npad1), mode="constant")

	dataLoader = DataLoader(PatchDatasetGPU(io, patch_size=patch_size, stride_size=stride_size), shuffle=False, batch_size = batch_size, num_workers = 0)

	output = np.empty((io.shape[1],io.shape[2], n_classes), np.float32)
	for batch_arr, coords in dataLoader:
		batch_arr = batch_arr.to(device, non_blocking=True, memory_format=torch.channels_last)  # ,channels last can increase performance!
		with torch.inference_mode(True), autocast(device_type='cuda', dtype=torch.float16):

			output_batch = model(batch_arr)
#             print(output_batch.shape)
		output_batch = output_batch[:,:,stride_size//2:-stride_size//2,stride_size//2:-stride_size//2]  # by cutting of the stride here we recuce the size of data.
		output_batch = output_batch.cpu().numpy().astype(np.float32)
		output_batch = output_batch.transpose((0, 2, 3, 1))

		output = populate(output, output_batch, coords.numpy(), stride_size)  # can this be faster?
	output = output[0:io_shape_orig[1], 0:io_shape_orig[2], :] #remove paddind, crop back
	output = output.transpose((1,0,2))  # ordering in extract_patches is different from numpy.
	if class_output == 'intensity':
		return F.softmax(torch.from_numpy(output), dim=2).numpy()
	elif class_output == 'color':
		return (output.argmax(axis=2) / (output.shape[-1] - 1)  * 255).astype(np.uint8)
	else:
		return output.argmax(axis=2)


def classify_unet(io, model, device, n_classes= 2, batch_size = 64, patch_size = 256, num_workers=8, class_output = 'color'):
	model.eval()
	io_shape_orig = np.array(io.shape)
	stride_size = patch_size//2

	#add half the stride as padding around the image, so that we can crop it away later
	io = np.pad(io, [(stride_size//2, stride_size//2), (stride_size//2, stride_size//2), (0, 0)], mode="reflect")

	io_shape_wpad = np.array(io.shape)

	#pad to match an exact multiple of unet patch size, otherwise last row/column are lost
	npad0 = int(np.ceil(io_shape_wpad[0] / patch_size) * patch_size - io_shape_wpad[0])
	npad1 = int(np.ceil(io_shape_wpad[1] / patch_size) * patch_size - io_shape_wpad[1])

	io = np.pad(io, [(0, npad0), (0, npad1), (0, 0)], mode="constant")

	dataLoader = DataLoader(PatchDataset(io), shuffle=False, pin_memory=True, batch_size = batch_size, num_workers = num_workers)

	#in case we have a large network, lets cut the list of tiles into batches
	# output = np.zeros((0,n_classes,patch_size,patch_size))
	output = np.empty((io.shape[0],io.shape[1], n_classes), np.float32)

	for batch_arr, coords in dataLoader:
		batch_arr = batch_arr.to(device, non_blocking=True, memory_format=torch.channels_last)
		with torch.no_grad(), autocast(device_type='cuda', dtype=torch.float16):
#             ipdb.set_trace()
			output_batch = model(batch_arr)
		output_batch = output_batch[:,:,stride_size//2:-stride_size//2,stride_size//2:-stride_size//2]
		output_batch = output_batch.cpu().numpy().astype(np.float32)
		output_batch = output_batch.transpose((0, 2, 3, 1))
		output = populate(output, output_batch, coords.numpy(), stride_size)  # can this be faster?
	output = output[0:io_shape_orig[0], 0:io_shape_orig[1], :] #remove paddind, crop back
	if class_output == 'intensity':
		return output # output.argmax(axis=2) if class_output else (output.argmax(axis=2) / (output.shape[-1] - 1)  * 255).astype(np.uint8)
	elif class_output == 'color':
		return (output.argmax(axis=2) / (output.shape[-1] - 1)  * 255).astype(np.uint8)
	else:
		return output.argmax(axis=2)

def extract_patch(fname, x, y, width, height, level, mpp=None, correct_bounds=False):
	import openslide
	slide = openslide.open_slide(fname)

	if mpp:
		x = int(x/mpp)
		y = int(y/mpp)
	if correct_bounds:
		x += int(slide.properties['openslide.bounds-x'])
		y += int(slide.properties['openslide.bounds-y'])
	img = np.asarray(slide.read_region((x, y), level, (width, width)), dtype = np.uint8)[:, :, 0:3]
	return img


def binary_to_color(img, color):
	if type(color) == int:
		c = np.asarray(np.asarray(matplotlib.cm.tab10(color%10)[0:3]) *255,dtype=np.uint8)
	elif np.max(np.ceil(color)) == 1 and type(color) != int:
		c = np.asarray(np.asarray(color, np.float64)*255, np.uint8)
	else:
		c = np.asarray(color, np.uint8)

	if len(img.shape) == 3:
		img = img[:,:,0]
	img_n = np.zeros((*img.shape, 3), dtype=np.uint8)
	img_n[np.where(img)] = c
	return img_n


def overlay(mask, img, alpha=0.4, color=0):
	mask = cv2.resize(np.asarray(mask, np.uint8), (img.shape[1], img.shape[0]), cv2.INTER_NEAREST)
	img_a_t = img/255 * (alpha * mask/255) + (np.asarray((np.invert(mask)/255),dtype=np.uint8)*img/255)
	img_a_t += (1-alpha)*binary_to_color(mask, color)/255
	return np.asarray(img_a_t*255, dtype=np.uint8)


def color_to_binary(mask, color):
	mask = np.asarray(mask == color)*255
	return mask


def cmap_to_color(idx):
	searching = np.asarray(np.asarray(matplotlib.cm.tab10(idx)[0:3]) *255,dtype=np.uint8)
	return searching