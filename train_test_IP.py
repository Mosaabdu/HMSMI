import numpy as np
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
import time
from torch.utils.data import Dataset
from tqdm import tqdm

from models.HMSMI import HybridSwinMambaHSI

from utils.datasets import *
from utils import get_cls_map


'''Hyperparameter Settings'''
epochs = 50
learn_rate = 0.001  # 0.001
BATCH_SIZE_TRAIN = 64
mtg_scales = [(1, 1, 1), (3, 3, 3), (5, 5, 5)] #[(1, 1, 1), (3, 3, 3), (5, 5, 5)] [(1, 1, 1), (5, 5, 5), (9, 9, 9)] [(3,3,3), (5,5,5), (7,7,7)]
'''Equipment parameter setting'''
workers = 0
ngpu = 1
run_num = 1

cudnn.benchmark = True
torch.cuda.empty_cache()


'''Global variable declaration'''
global test_ratio, class_num, pca_components, same_samples_num, randomState

'''Pattern selection of training samples'''
train_samples_type = ['ratio', 'same_num'][0]
if train_samples_type == 'same_num':
    same_samples_num = 10

'''Selection of PCA dimensionality reduction'''
pca_type = ['True', 'False'][0]


def create_data_loader():
    X, y = loadData(dataset=dataset, preprocess_scal='True')

    print('Hyperspectral data shape: ', X.shape)
    print('Label shape: ', y.shape)

    # ######### Standardization Start ##########################
    height, width, channel = X.shape  # SD on dataset
    X = X.reshape(height * width, channel)
    X -= np.min(X, axis=0)
    X /= np.max(X, axis=0)
    X = X.reshape(height, width, channel)
    #############################################################

    print('\n... ... PCA tranformation ... ...')
    if pca_type == 'True':
        X_pca = applyPCA(X, numComponents=pca_components)
    else:
        X_pca = X
    print('Data shape after PCA: ', X_pca.shape)

    print('\n... ... create data cubes ... ...')
    X_pca, y_all = createImageCubes(X_pca, y, windowSize=patch_size)
    print('Data cube X shape: ', X_pca.shape)
    print('Data cube y_all shape: ', y_all.shape)

    print('\n... ... create train & test data ... ...')
    if train_samples_type == 'ratio':
        Xtrain, Xtest, ytrain, ytest = splitTrainTestSet(X_pca, y_all, test_ratio)
        print(f'train samples type : {train_samples_type}, test ratio : {test_ratio}')
    else:
        Xtrain, Xtest, ytrain, ytest = Split_Train_Test_Num_Set(X_pca, y_all, class_num=class_num,
                                                                num_per_class=same_samples_num)
        print(f'train samples type : {train_samples_type}, same samples num : {same_samples_num}')
    print('Xtrain shape: ', Xtrain.shape)
    print('Xtest  shape: ', Xtest.shape)
    print('ytrain shape: ', ytrain.shape)
    print('ytest  shape: ', ytest.shape)

    # Find unique elements and their counts
    unique_train_elements, train_counts = np.unique(ytrain, return_counts=True)
    unique_test_elements, test_counts = np.unique(ytest, return_counts=True)

    # Print the unique elements and their counts
    for element, count in zip(unique_train_elements, train_counts):
        print(f"Train Element {element} appears {count} times.")
    for element, count in zip(unique_test_elements, test_counts):
        print(f"TEST Element {element} appears {count} times.")

    X = X_pca.reshape(-1, patch_size, patch_size, pca_components, 1)
    Xtrain = Xtrain.reshape(-1, patch_size, patch_size, pca_components, 1)
    Xtest = Xtest.reshape(-1, patch_size, patch_size, pca_components, 1)
    print('before transpose: Xtrain shape: ', Xtrain.shape)
    print('before transpose: Xtest  shape: ', Xtest.shape)

    X = X.transpose(0, 4, 3, 1, 2)
    Xtrain = Xtrain.transpose(0, 4, 3, 1, 2)
    Xtest = Xtest.transpose(0, 4, 3, 1, 2)
    print('after transpose: Xtrain shape: ', Xtrain.shape)
    print('after transpose: Xtest  shape: ', Xtest.shape)

    X = TestDataSet(X, y_all)
    trainset = TrainDataSet(Xtrain, ytrain)
    testset = TestDataSet(Xtest, ytest)
    train_loader = torch.utils.data.DataLoader(dataset=trainset,
                                               batch_size=BATCH_SIZE_TRAIN,
                                               shuffle=True,
                                               num_workers=workers,
                                               )
    test_loader = torch.utils.data.DataLoader(dataset=testset,
                                              batch_size=BATCH_SIZE_TRAIN,
                                              shuffle=False,
                                              num_workers=workers,
                                              )
    all_data_loader = torch.utils.data.DataLoader(dataset=X,
                                                  batch_size=BATCH_SIZE_TRAIN,
                                                  shuffle=False,
                                                  num_workers=workers,
                                                  )

    return train_loader, test_loader, all_data_loader, y


def _infer_class_counts_from_loader(train_loader, num_classes):
    """Try to get per-class counts from dataset; otherwise do a quick pass."""
    ds = getattr(train_loader, "dataset", None)
    lbl = None
    for attr in ("y", "labels", "targets"):
        if ds is not None and hasattr(ds, attr):
            arr = getattr(ds, attr)
            try:
                lbl = np.asarray(arr, dtype=np.int64).reshape(-1)
            except Exception:
                pass
            if lbl is not None:
                break
    if lbl is None:
        # one quick pass; loaders can be iterated multiple times safely
        counts = np.zeros(num_classes, dtype=np.int64)
        for _, y in train_loader:
            y = y.detach().cpu().numpy().astype(np.int64).reshape(-1)
            for c in y:
                if 0 <= c < num_classes:
                    counts[c] += 1
        return counts
    return np.bincount(lbl, minlength=num_classes)

def train(train_loader, epochs, run):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("cuda:0" if torch.cuda.is_available() else "cpu")

    net = HybridSwinMambaHSI(
        in_channels=pca_components,
        num_classes=class_num,
        dim=48,
        patch=patch_size,
        mtg_scales=mtg_scales
    ).to(device)

    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"Device: {device}, Trainable Params: {trainable_params:,}")

    if torch.cuda.is_available() and ngpu > 1:
        net = nn.DataParallel(net, device_ids=list(range(ngpu)))

    criterion = nn.CrossEntropyLoss().to(device)

    optimizer = optim.Adam(net.parameters(), lr=learn_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=40, gamma=0.1)  # IP:40  UP :50  SAL:40

    # Class counts → weights
    class_counts = _infer_class_counts_from_loader(train_loader, class_num)
    print("TRAIN class counts:", class_counts.tolist())

    total_loss = 0
    train_Start_time = time.perf_counter()
    for epoch in range(epochs):
        net.train()
        tr_loss, tr_correct, n = 0.0, 0, 0
        for i, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = net(data)

            if len(outputs.shape) == 1:
                outputs = torch.unsqueeze(outputs, dim=0)
            loss = criterion(outputs, target)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item()
            tr_loss += loss.item() * data.size(0)
            tr_correct += (outputs.argmax(1) == target).sum().item()
            n += data.size(0)
        tr_loss /= max(1, n)
        tr_acc = tr_correct / max(1, n)

        scheduler.step()

        print(f"Epoch: %d | loss avg: %.4f | current loss: %.5f | train_loss {tr_loss:.4f} accuracy {tr_acc:.4f}" % (epoch + 1,
                                                                         total_loss / (epoch + 1),
                                                                         loss.item()))
    print('Finished Training')
    train_end_time = time.perf_counter()
    torch.save(net, SAVE_PATH + 'Run' + str(run) +"_IP_model_last.pth")
    print("Training time: {:.3f} seconds".format(train_end_time - train_Start_time))
    return net, device

def My_test(device, net, test_loader):
    count = 0
    net.eval()
    y_pred_test = 0
    y_test = 0
    with torch.no_grad():
        test_Start_time = time.perf_counter()
        for inputs, labels in tqdm(test_loader):
            inputs = inputs.to(device)
            outputs = net(inputs)
            if len(outputs.shape) != 2:
                continue
            else:
                outputs = np.argmax(outputs.detach().cpu().numpy(), axis=1)
            if count == 0:
                y_pred_test = outputs
                y_test = labels
                count = 1
            else:
                y_pred_test = np.concatenate((y_pred_test, outputs))
                y_test = np.concatenate((y_test, labels))
        print('Finished Testing')
        test_end_time = time.perf_counter()
        print("Testing time: {:.3f} seconds".format(test_end_time - test_Start_time))
    return y_pred_test, y_test


if __name__ == '__main__':
    SAVE_PATH = "results/IP/"
    datasets = ['IP']
    for d in range(len(datasets)):
        dataset = datasets[d]
        if dataset == 'IP':
            class_num = 16
            pca_components = 64
            patch_size = 11
            learn_rate = 0.001
            test_ratio = 0.95
        elif dataset == 'PU':
            class_num = 9
            pca_components = 16
            patch_size = 11
            learn_rate = 0.001
            test_ratio = 0.995
        elif dataset == 'Houston2013':
            class_num = 15
            pca_components = 80
            patch_size = 7
            learn_rate = 0.001
            test_ratio = 0.99
        elif dataset == 'WHLK':  # Train 1.2% (99.16,98.59,94.88)% 10 times avg
            class_num = 9
            pca_components = 32
            patch_size = 9
            learn_rate = 0.001
            test_ratio = 0.995
        elif dataset == 'QUH_TDW':
            class_num = 18
            pca_components = 16
            patch_size = 9
            learn_rate = 0.001
            test_ratio = 0.998
        elif dataset == 'QUH_QY':
            class_num = 6
            pca_components = 8
            patch_size = 1
            learn_rate = 0.001
            test_ratio = 0.999
        elif dataset == 'QUH_QP':
            class_num = 10
            pca_components = 8
            patch_size = 1
            learn_rate = 0.001
            test_ratio = 0.999

        OA = []
        AA = []
        KAPPA = []
        Each_Accuracy = []
        train_loader, test_loader, all_data_loader, y_all = create_data_loader()

        for run in range(run_num):
            print(f'run num : {run}')
            tic1 = time.perf_counter()
            net, device = train(train_loader, epochs=epochs, run=run)

            toc1 = time.perf_counter()
            tic2 = time.perf_counter()
            y_pred_test, y_test = My_test(device, net, test_loader)
            toc2 = time.perf_counter()

            classification, oa, confusion, each_acc, aa, kappa = acc_reports(y_test, y_pred_test,
                                                                             dataset=dataset)
            OA.append(oa)
            AA.append(aa)
            KAPPA.append(kappa)
            Each_Accuracy.append(each_acc)
            classification = str(classification)
            file_name = SAVE_PATH + dataset + '_' + str(run) + '_' + str(patch_size) + "_.txt"
            with open(file_name, 'w') as x_file:
                x_file.write('{} Overall accuracy (%)'.format(np.around(oa, decimals=2)))
                x_file.write('\n')
                x_file.write('{} Average accuracy (%)'.format(np.around(aa, decimals=2)))
                x_file.write('\n')
                x_file.write('{} Kappa accuracy (%)'.format(np.around(kappa, decimals=2)))
                x_file.write('\n')
                x_file.write('{} Each accuracy (%)'.format(np.around(each_acc, decimals=2)))
                x_file.write('\n')
                x_file.write('{}'.format(classification))
                x_file.write('\n')
                x_file.write('{}'.format(confusion))
            print('write successful')
