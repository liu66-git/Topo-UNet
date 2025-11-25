from .modules import *
import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, bath_normal=False):
        super(DoubleConv, self).__init__()
        channels = out_channels / 2
        if in_channels > out_channels:
            channels = in_channels / 2

        channels = int(channels)
        layers = [
            # in_channels：输入通道数
            # channels：输出通道数
            # kernel_size：卷积核大小
            # stride：步长
            # padding：边缘填充
            nn.Conv3d(in_channels, channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),

            nn.Conv3d(channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True)
        ]
        if bath_normal: # 如果要添加BN层
            layers.insert(1, nn.BatchNorm3d(channels))
            layers.insert(len(layers) - 1, nn.BatchNorm3d(out_channels))

        # 构造序列器
        self.double_conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.double_conv(x)

class DownSampling(nn.Module):
    def __init__(self, in_channels, out_channels, batch_normal=False):
        super(DownSampling, self).__init__()
        self.maxpool_to_conv = nn.Sequential(
            nn.MaxPool3d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels, batch_normal)
        )

    def forward(self, x):
        return self.maxpool_to_conv(x)

class Downconvbilstm(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Downconvbilstm, self).__init__()
        self.maxpool_to_conv = nn.Sequential(
            nn.MaxPool3d(kernel_size=2, stride=2),
            ConvBiLSTM(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_to_conv(x)


class LastConv(nn.Module):
    def __init__(self, in_channels, out_channels ):
        super(LastConv, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class DoubleConv_pj(nn.Module):
    def __init__(self, in_channels, out_channels, bath_normal=False):
        super(DoubleConv_pj, self).__init__()
        channels = out_channels / 2
        if in_channels > out_channels:
            channels = in_channels / 2

        channels = int(channels)
        layers = [
            # in_channels：输入通道数
            # channels：输出通道数
            # kernel_size：卷积核大小
            # stride：步长
            # padding：边缘填充
            nn.Conv3d(in_channels, channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),

            nn.Conv3d(channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            
            ConvBiLSTM(out_channels, out_channels)
            
        ]
        if bath_normal: # 如果要添加BN层
            layers.insert(1, nn.BatchNorm3d(channels))
            layers.insert(len(layers) - 1, nn.BatchNorm3d(out_channels))

        # 构造序列器
        self.double_conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.double_conv(x)

class DownSampling_pj(nn.Module):
    def __init__(self, in_channels, out_channels, batch_normal=False):
        super(DownSampling_pj, self).__init__()
        self.maxpool_to_conv = nn.Sequential(
            nn.MaxPool3d(kernel_size=2, stride=2),
            DoubleConv_pj(in_channels, out_channels, batch_normal)
        )

    def forward(self, x):
        return self.maxpool_to_conv(x)
   
   
class Topo_UNet(nn.Module):
    def __init__(self, in_channels, num_classes=1, num_auxiliary=1, batch_normal=False, bilinear=True):
        super(Topo_UNet, self).__init__()
        self.in_channels = in_channels
        self.batch_normal = batch_normal
        self.bilinear = bilinear

        self.inputs_1 = DoubleConv_pj(in_channels, 32, self.batch_normal)
        
        self.down_1_1 = DownSampling_pj(32, 64, self.batch_normal)
        self.down_2_1 = DownSampling_pj(64, 128, self.batch_normal)
        self.down_3_1 = DownSampling_pj(128, 256, self.batch_normal)

        self.upconv1 = DoubleConv(128+256, 128, self.batch_normal)
        self.upconv2 = DoubleConv(64+128, 64, self.batch_normal)
        self.upconv3 = DoubleConv(32+64, 32 , self.batch_normal)

        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        # self.outputs = LastConv(32, num_classes)
        # 主任务输出
        self.outputs_main = LastConv(32, num_classes)
        # 辅助任务输出，用于预测血管的高斯结果
        self.outputs_aux = LastConv(32, num_auxiliary)

    def forward(self, x):
        # down 部分
        x1 = self.inputs_1(x)
        
        x2 = self.down_1_1(x1)
        x3 = self.down_2_1(x2)
        x4 = self.down_3_1(x3)

        # convlstm+up 部分
        up1 = self.up(x4)
        cat1 = torch.cat([up1,x3], dim=1)
        upconv1 = self.upconv1(cat1)

        up2 = self.up(upconv1)
        cat2 = torch.cat([up2,x2], dim=1)
        upconv2 = self.upconv2(cat2)

        up3 = self.up(upconv2)
        cat3 = torch.cat([up3,x1], dim=1)
        upconv3 = self.upconv3(cat3)

        # x = self.outputs(upconv3)
        output_main = self.outputs_main(upconv3)
        output_aux = self.outputs_aux(upconv3)
        
        output_main = torch.sigmoid(output_main)
        output_aux = torch.relu(output_aux)
        
        return output_main, output_aux
        

class UNet3D_baseline(nn.Module):
    def __init__(self, in_channels, num_classes=1, batch_normal=False, bilinear=True):
        super(UNet3D_baseline, self).__init__()
        self.in_channels = in_channels
        self.batch_normal = batch_normal
        self.bilinear = bilinear

        self.inputs_1 = DoubleConv(in_channels, 32, self.batch_normal)
        
        self.down_1_1 = DownSampling(32, 64, self.batch_normal)
        self.down_2_1 = DownSampling(64, 128, self.batch_normal) 
        self.down_3_1 = DownSampling(128, 256, self.batch_normal)

        self.upconv1 = DoubleConv(128+256, 128, self.batch_normal)
        self.upconv2 = DoubleConv(64+128, 64, self.batch_normal)
        self.upconv3 = DoubleConv(32+64, 32 , self.batch_normal)

        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        self.outputs = LastConv(32, num_classes)

    def forward(self, x):
        # down 部分
        x1 = self.inputs_1(x)
        x2 = self.down_1_1(x1)
        x3 = self.down_2_1(x2)
        x4 = self.down_3_1(x3)

        # convlstm+up 部分
        up1 = self.up(x4)
        cat1 = torch.cat([up1,x3], dim=1)
        upconv1 = self.upconv1(cat1)

        up2 = self.up(upconv1)
        cat2 = torch.cat([up2,x2], dim=1)
        upconv2 = self.upconv2(cat2)

        up3 = self.up(upconv2)
        cat3 = torch.cat([up3,x1], dim=1)
        upconv3 = self.upconv3(cat3)

        x = self.outputs(upconv3)
        
        x = torch.sigmoid(x)

        return x
    

   
class UNet3D_baseline_multask(nn.Module):
    def __init__(self, in_channels, num_classes=1, num_auxiliary=1, batch_normal=False, bilinear=True):
        super(UNet3D_baseline_multask, self).__init__()
        self.in_channels = in_channels
        self.batch_normal = batch_normal
        self.bilinear = bilinear

        self.inputs_1 = DoubleConv(in_channels, 32, self.batch_normal)
        
        self.down_1_1 = DownSampling(32, 64, self.batch_normal)
        self.down_2_1 = DownSampling(64, 128, self.batch_normal)
        self.down_3_1 = DownSampling(128, 256, self.batch_normal)

        self.upconv1 = DoubleConv(128+256, 128, self.batch_normal)
        self.upconv2 = DoubleConv(64+128, 64, self.batch_normal)
        self.upconv3 = DoubleConv(32+64, 32 , self.batch_normal)

        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        # self.outputs = LastConv(32, num_classes)
        # 主任务输出
        self.outputs_main = LastConv(32, num_classes)
        # 辅助任务输出，用于预测血管的高斯结果
        self.outputs_aux = LastConv(32, num_auxiliary)

    def forward(self, x):
        # down 部分
        x1 = self.inputs_1(x)
        
        x2 = self.down_1_1(x1)
        x3 = self.down_2_1(x2)
        x4 = self.down_3_1(x3)

        # convlstm+up 部分
        up1 = self.up(x4)
        cat1 = torch.cat([up1,x3], dim=1)
        upconv1 = self.upconv1(cat1)

        up2 = self.up(upconv1)
        cat2 = torch.cat([up2,x2], dim=1)
        upconv2 = self.upconv2(cat2)

        up3 = self.up(upconv2)
        cat3 = torch.cat([up3,x1], dim=1)
        upconv3 = self.upconv3(cat3)

        # x = self.outputs(upconv3)
        output_main = self.outputs_main(upconv3)
        output_aux = self.outputs_aux(upconv3)
        
        output_main = torch.sigmoid(output_main)
        output_aux = torch.relu(output_aux)
        
        return output_main, output_aux   
