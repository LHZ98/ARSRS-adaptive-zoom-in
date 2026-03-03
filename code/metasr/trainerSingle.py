import os
import math
from decimal import Decimal
import numpy as np
import utility
import pdb
import torch
from torch.autograd import Variable
from tqdm import tqdm
#from torchviz import make_dot

class TrainerSingle():
    def __init__(self, args, loader, my_model, my_loss, ckp):
        self.args = args
        self.scale = args.scale
        self.scale2 = args.scale2
        self.ckp = ckp
        self.loader_train = loader.loader_train
        self.loader_test = loader.loader_test
        self.model = my_model
        self.loss = my_loss
        self.optimizer = utility.make_optimizer(args, self.model)
        self.scheduler = utility.make_scheduler(args, self.optimizer)

        if self.args.load != '.':
            self.optimizer.load_state_dict(
                torch.load(os.path.join(ckp.dir, 'optimizer.pt'))
            )
            for _ in range(len(ckp.log)): self.scheduler.step()

        self.error_last = 1e8

    def train(self):
        self.scheduler.step()
        self.loss.step()
        epoch = self.scheduler.last_epoch + 1
        lr = self.scheduler.get_lr()[0]

        self.ckp.write_log(
            '[Epoch {}]\tLearning rate: {:.2e}'.format(epoch, Decimal(lr))
        )
        self.loss.start_log()
        self.model.train()
        
        device = torch.device('cpu' if self.args.cpu else 'cuda')
        
        timer_data, timer_model = utility.timer(), utility.timer()
        for batch, (lr, hr, _, idx_scale) in enumerate(self.loader_train):
            lr, hr = self.prepare(lr, hr)
            scale_noise = idx_scale // len(self.args.scale2)
            scale_sr = idx_scale % len(self.args.scale2)
            print('noise level: %f' %self.args.scale[scale_noise])
            print('up scale level: %f' %self.args.scale2[scale_sr])
            timer_data.hold()
            timer_model.tic()
            N,C,H,W = lr.size()

            _,_,outH,outW = hr.size()

            self.optimizer.zero_grad()
            sr = self.model(lr)
            loss = self.loss(sr, hr, self.args.scale[scale_noise]) ##
            
            if abs(loss.item()) < abs(self.args.skip_threshold * self.error_last):
                loss.backward()
                self.optimizer.step()
            else:
                print('Skip this batch {}! (Loss: {})'.format(
                    batch + 1, loss.item()
                ))

            timer_model.hold()

            if (batch + 1) % self.args.print_every == 0:
                self.ckp.write_log('[{}/{}]\t{}\t{:.1f}+{:.1f}s'.format(
                    (batch + 1) * self.args.batch_size,
                    len(self.loader_train.dataset),
                    self.loss.display_loss(batch),
                    timer_model.release(),
                    timer_data.release()))

            timer_data.tic()

        self.loss.end_log(len(self.loader_train))
        self.error_last = self.loss.log[-1, -1]

        if self.args.n_GPUs == 1:
            target = self.model
        else:
            target = self.model  #.module
        ## save models
        if epoch % 100 == 0:
            torch.save(
                target.state_dict(),
                os.path.join(self.ckp.dir,'model', 'model_{}.pt'.format(epoch))
            )

        #torch.save(
        #    self.loss.state_dict(Nis),
        #    os.path.join(self.ckp.dir,'model', 'disNum{}_{}.pt'.format(Nis, epoch))
        #)
        
    def test(self):  
        epoch = self.scheduler.last_epoch + 1
        self.ckp.write_log('\nEvaluation:')
        self.ckp.add_log(torch.zeros(1, len(self.scale)))
        self.model.eval()
        timer_test = utility.timer()
        device = torch.device('cpu' if self.args.cpu else 'cuda')

        with torch.no_grad():
            for idx_scale in range(len(self.scale)*len(self.scale2)):
                eval_acc = 0
                eval_acc_ssim = 0

                #scale_noise = self.args.scale[idx_scale // len(self.args.scale2)]
                #scale_sr = self.args.scale2[idx_scale % len(self.args.scale2)]
                scale_noise = idx_scale // len(self.args.scale2)
                scale_sr = idx_scale % len(self.args.scale2)

                self.loader_test.dataset.set_scale(idx_scale)

                for idx_img, (lr, hr, filename, _) in enumerate(self.loader_test):
                    filename = filename[0]
                    no_eval = (hr.nelement() == 1)
                    no_eval = 0
                    #print(lr.shape)
                    N,C,H,W = lr.size()
                    #H = (H // 8) * 8
                    #W = (W // 8) * 8
                    lr = lr[:,:,:H,:W]
                    if not no_eval:
                        lr, hr = self.prepare(lr, hr)
                    else:
                        lr, = self.prepare(lr)
                  
                    outH,outW = int(H*self.args.scale2[scale_sr]),int(W*self.args.scale2[scale_sr])

                    timer_test.tic()

                    sr = self.model(lr)
                    timer_test.hold()
                    sr = utility.quantize(sr, self.args.rgb_range)
                    _,_,H_s,W_s = sr.size()
                    sr = sr[:,:,:,:W_s]
                    save_list = [sr]
                    #save_list.extend([lr[:,:,:,:W//2], hr[:,:,:,:W_s//2]])
                    if not no_eval:
                        eval_acc += utility.calc_psnr(
                            sr[:,:,:H_s,:W_s], hr[:,:,:H_s,:W_s], scale_sr, self.args.rgb_range,
                            benchmark=self.loader_test.dataset.benchmark
                        )
                        eval_acc_ssim += utility.calc_ssim(                                      
                            sr[:,:,:H_s,:W_s], hr[:,:,:H_s,:W_s], scale_sr,
                            benchmark=self.loader_test.dataset.benchmark
                        )
                        
                        #print(' ')
                    if self.args.save_results:
                        a=1
                        self.ckp.save_results(filename, save_list, self.args.scale[scale_noise], self.args.scale2[scale_sr])

                print([eval_acc/len(self.loader_test), eval_acc_ssim/len(self.loader_test)])
                #self.ckp.log[-1, idx_scale] = eval_acc / len(self.loader_test)
                #best = self.ckp.log.max(0)

                #self.ckp.write_log(
                #    '[{} noisex{}srx{}]\tPSNR: {:.3f} SSIM: {:.4f} (Best: {:.3f} @epoch {})'.format(
                #    self.args.data_test,
                #    scale_noise,
                #    scale_sr,
                #    self.ckp.log[-1, idx_scale],
                #    eval_acc_ssim / len(self.loader_test),
                #    best[0][idx_scale],
                #    best[1][idx_scale] + 1
                #    )
                #)
        #self.ckp.write_log(
        #    'Total time: {:.2f}s\n'.format(timer_test.toc()), refresh=True
        #)
        #if not self.args.test_only:
        #    self.ckp.save(self, epoch, is_best=(best[1][0] + 1 == epoch))

    def prepare(self, *args):
        device = torch.device('cpu' if self.args.cpu else 'cuda')
        def _prepare(tensor):
            if self.args.precision == 'half': tensor = tensor.half()
            return tensor.to(device)

        return [_prepare(a) for a in args]

    def terminate(self):
        if self.args.test_only:
            self.test()
            return True
        else:
            epoch = self.scheduler.last_epoch + 1
            return epoch >= self.args.epochs

