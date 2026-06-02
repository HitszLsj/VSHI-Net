import math
import torch.nn
import torch.optim
import torchvision
import numpy as np
from model import *
from imp_subnet import *
from memorybank import *
import config as c
import datasets
import modules.Unet_common as common


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load(name, net, optim):
    state_dicts = torch.load(name)
    network_state_dict = {k: v for k, v in state_dicts['net'].items() if 'tmp_var' not in k}
    net.load_state_dict(network_state_dict)
    try:
        optim.load_state_dict(state_dicts['opt'])
    except:
        print('Cannot load optimizer for some reason or other')


def gauss_noise(shape):
    noise = torch.zeros(shape).cuda()
    for i in range(noise.shape[0]):
        noise[i] = torch.randn(noise[i].shape).cuda()

    return noise


def computePSNR(origin, pred):
    origin = np.array(origin)
    origin = origin.astype(np.float32)
    pred = np.array(pred)
    pred = pred.astype(np.float32)
    mse = np.mean((origin / 1.0 - pred / 1.0) ** 2)
    if mse < 1.0e-10:
        return 100
    return 10 * math.log10(255.0 ** 2 / mse)


net1 = Model1()
net1.cuda()
init_model(net1)
memory_bank = MemoryBank()
net1 = torch.nn.DataParallel(net1, device_ids=c.device_ids)
params_trainable1 = (list(filter(lambda p: p.requires_grad, net1.parameters())))
optim1 = torch.optim.Adam(params_trainable1, lr=c.lr, betas=c.betas, eps=1e-6, weight_decay=c.weight_decay)
weight_scheduler1 = torch.optim.lr_scheduler.StepLR(optim1, c.weight_step, gamma=c.gamma)
dwt = common.DWT()
iwt = common.IWT()

if c.pretrain:
    load(c.PRETRAIN_PATH1 + c.suffix_pretrain + '_1.pt', net1, optim1)

with torch.no_grad():
    net1.eval()
    for i, x in enumerate(datasets.testloader):
        for key in x:
            x[key] = x[key].to(device)

        cover = x['video']  # channels = 3
        secret = x['image']

        cover_cpu = cover.cpu()
        secret_cpu = secret.cpu()
                    
        #select
        memory_bank.init_from_map(cover_cpu, secret_cpu)
        cover_selected = memory_bank.get_cover()
        cover_selected = cover_selected.to(device)
                    
        input_n_gauss =  gauss_noise(secret.shape)

        cover_selected_dwt = dwt(cover_selected)
        secret_dwt = dwt(secret)
        n_gauss_dwt = dwt(input_n_gauss)        

        output_dwt = net1(torch.cat((cover_selected_dwt, secret_dwt, n_gauss_dwt), 1))
        output_stego_dwt = output_dwt.narrow(1, 0, 4 * c.channels_in)
        output_stego_dwt_low = output_stego_dwt.narrow(1, 0, c.channels_in)
                    
        output_stego = iwt(output_stego_dwt)
                    
        output_z_gauss = gauss_noise(secret_dwt.shape)
        output_k_gauss = gauss_noise(secret_dwt.shape)
                    
        rev_dwt = net1(torch.cat((output_stego_dwt, output_z_gauss, output_k_gauss), 1), rev=True)
        rev_secret_dwt = rev_dwt.narrow(1, 4 * c.channels_in, 4 * c.channels_in)
        rev_secret = iwt(rev_secret_dwt)

        torchvision.utils.save_image(cover_selected, c.TEST_PATH1_cover + '%.5d.png' % i)
        torchvision.utils.save_image(secret, c.TEST_PATH1_secret_1 + '%.5d.png' % i)

        torchvision.utils.save_image(output_stego, c.TEST_PATH1_steg_1 + '%.5d.png' % i)
        torchvision.utils.save_image(rev_secret, c.TEST_PATH1_secret_rev_1 + '%.5d.png' % i)

