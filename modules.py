
import torch.nn as nn
import torch.nn.functional as F

# ConvLSTM和ConvBiLSTM模型的基本记忆单元
class ConvLSTM_CELL(nn.Module):
    def __init__(self, in_c=1, out_c=32):
        super(ConvLSTM_CELL, self).__init__()

        # 遗忘门控制了上一时间步的细胞状态有多少被保留。
        self.conv_fx_lstm = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=True)     #是用于当前时间步输入 xt 的卷积层。
        self.conv_fh_lstm = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False)   #是用于上一时间步隐藏状态 hide_t_1 的卷积层。

        # 输入门控制了当前时间步的细胞状态有多少被更新。
        self.conv_ix_lstm = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=True)     #是用于当前时间步输入 xt 的卷积层。
        self.conv_ih_lstm = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False)   #是用于上一时间步隐藏状态 hide_t_1 的卷积层。

        # 单元状态更新候选值提供了更新细胞状态的可能值。
        self.conv_gx_lstm = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=True)     #是用于当前时间步输入 xt 的卷积层。
        self.conv_gh_lstm = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False)   #是用于上一时间步隐藏状态 hide_t_1 的卷积层。

        # 输出门控制了细胞状态有多少被输出到隐藏状态。
        self.conv_ox_lstm = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=True)     #是用于当前时间步输入 xt 的卷积层。
        self.conv_oh_lstm = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False)   #是用于上一时间步隐藏状态 hide_t_1 的卷积层。

    def forward(self, xt, time_step, cell_t_1, hide_t_1):
        """
        :param xt:          bz * in_c * h * w   输入数据，形状为 (batch_size, in_c, height, width)
        :param hide_t_1:    bz * out_c * h * w  上一时间步的隐藏状态，形状为 (batch_size, out_c, height, width)
        :param cell_t_1:    bz * out_c * h * w  上一时间步的细胞状态，形状为 (batch_size, out_c, height, width)
        :return:            cell_t, hide_t  当前时间步的细胞状态和隐藏状态
        """
        """在第一个时间步，细胞状态和隐藏状态都是基于当前输入 xt 来初始化的。
        计算输入门 it，细胞状态候选值 gt，输出门 ot。
        计算细胞状态 cell_t 和隐藏状态 hide_t。"""
        if time_step == 0:
            ix = self.conv_ix_lstm(xt)
            i_sum = ix
            it = torch.sigmoid(i_sum)

            gx = self.conv_gx_lstm(xt)
            g_sum = gx
            gt = torch.tanh(g_sum)

            ox = self.conv_ox_lstm(xt)
            o_sum = ox
            ot = torch.sigmoid(o_sum)

            cell_t = gt * it
            hide_t = ot * torch.tanh(cell_t)

        # """
        # 在后续时间步中，细胞状态和隐藏状态的更新是基于上一时间步的状态和当前输入的。
        # 计算忘记门 ft，输入门 it，细胞状态候选值 gt，输出门 ot。
        # 更新细胞状态 cell_t 和隐藏状态 hide_t。
        # """
        else:
            fx = self.conv_fx_lstm(xt)
            fh = self.conv_fh_lstm(hide_t_1)
            f_sum = fx + fh
            ft = torch.sigmoid(f_sum)

            ix = self.conv_ix_lstm(xt)
            ih = self.conv_ih_lstm(hide_t_1)
            i_sum = ix + ih
            it = torch.sigmoid(i_sum)

            gx = self.conv_gx_lstm(xt)
            gh = self.conv_gh_lstm(hide_t_1)
            g_sum = gx + gh
            gt = torch.tanh(g_sum)

            ox = self.conv_ox_lstm(xt)
            oh = self.conv_oh_lstm(hide_t_1)
            o_sum = ox + oh
            ot = torch.sigmoid(o_sum)

            # 当前的细胞状态 cell_t 是通过将保留的上一时间步的细胞状态（ft * cell_t_1）与写入的新的细胞状态（it * gt）相加得到的。
            # 这一过程确保了细胞状态在时间步之间的连续性，并融合了旧信息和新信息。
            cell_t = ft * cell_t_1 + it * gt
            hide_t = ot * torch.tanh(cell_t)

        return cell_t, hide_t

# 单向convlstm
# 输入二维数据的话尺寸为（batch size，time step，channel，height， width）
# 输入三维数据的话尺寸为（batch size，slices/depth，channel，height， width）
# 输出数据维度为（batch size，time step，out_c，height， width）
class ConvLSTM(nn.Module):
    # in_c 是输入的通道数，out_c 是输出的通道数（即隐藏状态的通道数）。
    def __init__(self, in_c=1, out_c=32):
        super(ConvLSTM, self).__init__()
        self.convlstm = ConvLSTM_CELL(in_c=in_c, out_c=out_c)

    def forward(self, xt):
        # 转换完（batch size，time step，channel，height， width）
        # xt = xt.permute(0, 2, 1, 3, 4) 
        xt = xt.permute(0,4,1,2,3)
        time_step = xt.shape[1]
        output = []
        cell = None
        hide = None

        # print(time_step)

        for t in range(time_step):
            input_data = xt[:,t,:,:,:]
            cell, hide = self.convlstm(input_data, t, cell, hide)

            output.append(hide)
        output_final = torch.stack(output,dim=1)
        # output_final = output_final.permute(0, 2, 1, 3, 4)
        output_final = output_final.permute(0,2,3,4,1)

        return output_final

# 双向convlstm
# 输入二维数据的话尺寸为（batch size，time step，channel，height， width）
# 输入三维数据的话尺寸为（batch size，slices/depth，channel，height， width）
# 输出数据维度为（batch size，2*out_c，height， width，time step）
class ConvBiLSTM(nn.Module):
    def __init__(self, in_c=1, out_c=32):
        super(ConvBiLSTM, self).__init__()
        self.forward_lstm = ConvLSTM_CELL(in_c=in_c, out_c=out_c)
        self.backward_lstm = ConvLSTM_CELL(in_c=in_c, out_c=out_c)
        self.convout = nn.Conv3d(out_c*2, out_c, kernel_size=1, stride=1, padding=0)

    def forward(self, xt):
        # 转换完（batch size，time step，channel，height， width）
        xt = xt.permute(0,4,1,2,3)
        # xt = xt.permute(0,2,1,3,4)
        time_step = xt.shape[1]
        output = []
        cell_f = None
        hide_f = None
        cell_b = None
        hide_b = None
        xt_f = xt
        # 反转输入序列，以便后向 LSTM 处理。
        xt_b = torch.flip(xt,dims=[1])

        iter_ = int(time_step)
        for t in range(iter_):
            input_data_f = xt_f[:,t,:,:,:]
            input_data_b = xt_b[:,t,:,:,:]

            cell_f, hide_f = self.forward_lstm(input_data_f, t, cell_f, hide_f)
            cell_b, hide_b = self.forward_lstm(input_data_b, t, cell_b, hide_b)

            # 将前向 LSTM 的隐藏状态 hide_f 和反向 LSTM 的隐藏状态 hide_b（翻转后的）在通道维度上拼接起来。
            out_bilstm = torch.cat((hide_f,torch.flip(hide_b,dims=[1])),dim=1)
            output.append(out_bilstm)

        # 将 output 列表中的张量堆叠成一个新的张量，维度为 (batch size, time step, 2 * out_c, height, width)。
        output_final = torch.stack(output,dim=1)
        output_final = output_final.permute(0,2,3,4,1)
        
        output_final= self.convout(output_final)

        return output_final

class ConvBiLSTM1(nn.Module):
    def __init__(self, in_c=1, out_c=32):
        super(ConvBiLSTM1, self).__init__()
        self.forward_lstm = ConvLSTM_CELL(in_c=in_c, out_c=out_c)
        self.backward_lstm = ConvLSTM_CELL(in_c=in_c, out_c=out_c)

    def forward(self, xt):
        # 转换完（batch size，time step，channel，height， width）
        xt = xt.permute(0,4,1,2,3)
        # xt = xt.permute(0,2,1,3,4)
        time_step = xt.shape[1]
        output = []
        cell_f = None
        hide_f = None
        cell_b = None
        hide_b = None
        xt_f = xt
        # 反转输入序列，以便后向 LSTM 处理。
        xt_b = torch.flip(xt,dims=[1])

        iter_ = int(time_step)
        for t in range(iter_):
            input_data_f = xt_f[:,t,:,:,:]
            input_data_b = xt_b[:,t,:,:,:]

            cell_f, hide_f = self.forward_lstm(input_data_f, t, cell_f, hide_f)
            cell_b, hide_b = self.forward_lstm(input_data_b, t, cell_b, hide_b)

            # 将前向 LSTM 的隐藏状态 hide_f 和反向 LSTM 的隐藏状态 hide_b（翻转后的）在通道维度上拼接起来。
            out_bilstm = torch.cat((hide_f,torch.flip(hide_b,dims=[1])),dim=1)
            output.append(out_bilstm)

        # 将 output 列表中的张量堆叠成一个新的张量，维度为 (batch size, time step, 2 * out_c, height, width)。
        output_final = torch.stack(output,dim=1)
        output_final = output_final.permute(0,2,3,4,1)
        

        return output_final

class DoubleConv3D(nn.Module):
    def __init__(self, input_channel, output_channel, mid_channel=None):
        super(DoubleConv3D, self).__init__()
        if not mid_channel:
            mid_channel = output_channel

        self.double_conv = nn.Sequential(
                nn.Conv3d(input_channel, mid_channel, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm3d(mid_channel),
                nn.ReLU(inplace=True),
                nn.Conv3d(mid_channel, output_channel, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm3d(output_channel),
                nn.ReLU(inplace=True)
        )
        self.dropout = nn.Dropout3d(p=0.2)

    def forward(self, input):
        out = self.double_conv(input)
        out = self.dropout(out)
        return out

class DownWithPooling(nn.Module):
    """Downscaling with maxpool then double conv"""
    """使用最大池化进行下采样，然后进行双卷积"""
    def __init__(self, in_channels, out_channels):
        super(DownWithPooling,self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool3d(2),
            DoubleConv3D(in_channels, out_channels)
        )

    def forward(self, input):
        out = self.maxpool_conv(input)
        return out

class DownWithStrideConv(nn.Module):
    """Downscaling with maxpool then double conv"""
    """使用步幅卷积进行下采样"""
    def __init__(self, in_channels, out_channels):
        super(DownWithStrideConv,self).__init__()
        self.down_conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=[1,2,2], stride=[1,2,2]),
            DoubleConv3D(out_channels, out_channels)
        )

    def forward(self, input):
        out = self.down_conv(input)
        return out

class UpInterpolateConv(nn.Module):
    # 首先使用插值方法对输入进行上采样（放大），然后通过 DoubleConv3D 进行特征提取。插值方法用于增加空间维度的大小。
    def __init__(self,in_channels, out_channels,scale=2,mode="bilinear"):
        super(UpInterpolateConv,self).__init__()
        self.scale = scale
        self.mode = mode
        self.up = DoubleConv3D(in_channels, out_channels)

    def forward(self, input):
        # 插值，上采样因子由 scale 参数指定，插值的模式由 mode 参数指定。
        out = F.interpolate(input, scale_factor=self.scale, mode=self.mode)
        out = self.up(out)

        return out

class UpDeConv(nn.Module):
    # 使用 3D 转置卷积（反卷积）进行上采样，然后通过 DoubleConv3D 进行特征提取。
    def __init__(self, in_channels, out_channels):
        super(UpDeConv, self).__init__()
        self.up = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv3D(in_channels, out_channels)

    def forward(self, input):
        out = self.up(input)
        out = self.conv(out)

        return out

class MidOutConv(nn.Module):
    # 定义了中间层输出的卷积操作。它通过 DoubleConv3D 提取特征，然后通过 1x1 卷积将特征图的通道数调整到输出通道数。
    def __init__(self, in_channels, out_channels):
        super(MidOutConv, self).__init__()
        self.conv = DoubleConv3D(in_channels, in_channels,in_channels*2)
        self.out = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, input):
        out = self.conv(input)
        out = self.out(out)
        return out

class OutConv(nn.Module):
    # 通过一个 1x1 卷积将输入的通道数调整为所需的输出通道数。
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, input):
        out = self.conv(input)

        return out
