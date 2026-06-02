# RRDB
nf = 3
gc = 32

# Super parameters
clamp = 2.0
channels_in = 3
log10_lr = -5.5
lr = 10 ** log10_lr
lr3 = lr
epochs = 500
weight_decay = 1e-5
init_scale = 0.01

clip_len = 9
clip_height = 128
clip_width = 128

device_ids = [0]
single_device = True

#image_cropping
window_size = 64
stride = 64
patches_len = 4

# Super loss
lamda_reconstruction_1 = 1
lamda_reconstruction_2 = 1
lamda_reconstruction_3 = 1
lamda_guide_1 = 2
lamda_guide_2 = 2
lamda_guide_3 = 2
lamda_z_1 = 1
lamda_z_2 = 1
lamda_z_3 = 1

# Super Key
lamda_global_key = 1
lamda_local_key = 1

# Train:

#TODO
batch_size = 3

cropsize = 128
betas = (0.5, 0.999)
weight_step = 200
gamma = 0.98

# Val:
cropsize_val_paris = 128
cropsize_val_imagenet = 128

cropsize_test_paris = 128
cropsize_test_imagenet = 128

#TODO
batchsize_val = 3
shuffle_val = False
val_freq = 1

batchsize_test = 3
shuffle_test = False

# Dataset
Dataset_mode = 'ImageNet'  # PARIS / ImageNet
Dataset_VAL_mode = 'ImageNet'  # PARIS / ImageNet

TRAIN_PATH_PARIS = ''
VAL_PATH_PARIS = ''

TRAIN_PATH_IMAGENET = '/home/u220110906/jupyterlab/Imagenet/train/'
VAL_PATH_IMAGENET = '/home/u220110906/jupyterlab/Imagenet/test/'

VIDEO_TRAIN_PATH = '/home/u220110906/jupyterlab/hmdb51'
VIDEO_VAL_PATH = '/home/u220110906/jupyterlab/hmdb51'

# Saving checkpoints:
MODEL_PATH1 = '/home/u220110906/jupyterlab/demo_v2/model1/'
MODEL_PATH2 = '/home/u220110906/jupyterlab/demo_v2/model2/'
MODEL_PATH3 = '/home/u220110906/jupyterlab/demo_v2/model3/'
checkpoint_on_error = True
SAVE_freq = 1

TEST_PATH1 = '/home/u220110906/jupyterlab/demo_v2/test/image1/'
TEST_PATH2 = '/home/u220110906/jupyterlab/demo_v2/test/image2/'
TEST_PATH3 = '/home/u220110906/jupyterlab/demo_v2/test/image3/'

TEST_PATH1_cover = TEST_PATH1 + 'cover/'
TEST_PATH1_secret_1 = TEST_PATH1 + 'secret_1/'
TEST_PATH1_steg_1 = TEST_PATH1 + 'steg_1/'
TEST_PATH1_secret_rev_1 = TEST_PATH1 + 'secret-rev_1/'

TEST_PATH2_cover = TEST_PATH2 + 'cover/'
TEST_PATH2_secret_1 = TEST_PATH2 + 'secret_1/'
TEST_PATH2_secret_2 = TEST_PATH2 + 'secret_2/'
TEST_PATH2_steg_1 = TEST_PATH2 + 'steg_1/'
TEST_PATH2_steg_2 = TEST_PATH2 + 'steg_2/'
TEST_PATH2_secret_rev_1 = TEST_PATH2 + 'secret-rev_1/'
TEST_PATH2_secret_rev_2 = TEST_PATH2 + 'secret-rev_2/'

TEST_PATH3_cover = TEST_PATH3 + 'cover/'
TEST_PATH3_secret_1 = TEST_PATH3 + 'secret_1/'
TEST_PATH3_secret_2 = TEST_PATH3 + 'secret_2/'
TEST_PATH3_secret_3 = TEST_PATH3 + 'secret_3/'
TEST_PATH3_steg_1 = TEST_PATH3 + 'steg_1/'
TEST_PATH3_steg_2 = TEST_PATH3 + 'steg_2/'
TEST_PATH3_steg_3 = TEST_PATH3 + 'steg_3/'
TEST_PATH3_secret_rev_1 = TEST_PATH3 + 'secret-rev_1/'
TEST_PATH3_secret_rev_2 = TEST_PATH3 + 'secret-rev_2/'
TEST_PATH3_secret_rev_3 = TEST_PATH3 + 'secret-rev_3/'

# Load:
suffix_load = 'model_checkpoint_00035'
train_next = True

trained_epoch = 35

pretrain = False
PRETRAIN_PATH1 = '/home/u220110906/jupyterlab/demo_v2/model1/'
PRETRAIN_PATH2 = '/home/u220110906/jupyterlab/demo_v2/model2/'
PRETRAIN_PATH3 = '/home/u220110906/jupyterlab/demo_v2/model3/'
suffix_pretrain = 'model_checkpoint_00024'