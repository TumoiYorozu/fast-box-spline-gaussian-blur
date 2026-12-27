# 差分と累積和による高速ガウスぼかし

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus)](src/gaussian_blur.h)
[![CUDA](https://img.shields.io/badge/CUDA-optional-76B900?logo=nvidia)](src/gaussian_blur_cuda.cu)
[![License](https://img.shields.io/badge/code%20license-MIT-blue)](#ライセンス)

[English](README.md)

box blur（平均を取るだけのぼかし）の繰り返しや 2 次スプラインでガウスぼかしを近似し、差分と累積和で高速に計算する、C++ と CUDA のプログラムです。定義どおりに重み付き平均を取るのと違い、ぼかしを大きくしても計算時間がほとんど増えません。

このリポジトリの目的は、新しい手法の提案ではなく、既存の手法のサーベイです。box blur の繰り返しでガウスぼかしを高速に計算する方法は 1980 年代から知られていて [1]、[3]、[4]、その後も多くの論文が発表されてきました。しかし、実装が公開されていない論文が多く、公開されていても、今の CPU や GPU に向けたものとは限りません。そこで、主な手法を文献の説明をもとに実装し直し、速さと精度を同じ条件で比べました。CUDA で累積和を計算する部分は、GPU Gems 3 の解説 [21] が参考になります。

比較の結果をもとに作った関数が `gaussian_blur` で、コマンドラインからも C++ からも使えます。

- **`gaussian_blur`**: 画像全体を同じ sigma（ぼかしの大きさ）でぼかします。box blur の回数を選べるほか、より精度の高い 2 次スプライン [10] も使えます。
- **`splat_blur`**: 画素ごとに違う sigma でぼかします [23]。被写界深度（DoF）の表現などに使えます。
- **比較用の実装**: 文献にあるほかの計算方法です（[比較の結果](#文献の手法との比較)）。

`gaussian_blur` と `splat_blur` には、CPU 版（1 スレッド）と GPU 版があります。`gaussian_blur` の計算時間は、1920 x 1080 のカラー画像、sigma 20 で、CPU が約 3 ms、GPU が約 0.24 ms です（[速度](#速度)）。sigma が小さいときは、普通の畳み込みのほうが速かったり正確だったりします。

| 入力 | sigma 5 | sigma 20 | sigma 60 |
|---|---|---|---|
| ![](sample/input.jpg) | ![](sample/sigma_5.jpg) | ![](sample/sigma_20.jpg) | ![](sample/sigma_60.jpg) |

## 使い方

C++17 のコンパイラーと OpenCV 4 が必要です（`sudo apt install libopencv-dev pkg-config`）。`nvcc` にパスが通っていれば、`make` が CUDA 版も一緒にビルドします。

```sh
make
make test
make bench     # Python と matplotlib が必要
make compare   # 既知の手法を比べる

./blur input.png output.png --sigma=20
./blur input.png output.png --sigma=20 --passes=4
./blur input.png output.png --sigma=20 --spline
./blur input.png output.png --sigma=20 --cuda
./blur input.png output.png --sigma=20 --depth=depth.png --focus=0.5 --spline
```

`--passes` は box blur の回数です。`--spline` を付けると [2 次スプライン](#2-次スプライン)を使います。`--depth` にデプスマップを渡すと、[画素ごとに sigma を変えます](#画素ごとに-sigma-を変えるsplat)。このときの sigma は `sigma * |depth - focus|` で、depth は黒が 0、白が 1 です。

C++ から使うときは、ヘッダーをインクルードし、内部で使う累積和の型をテンプレート引数で指定します。2 番目の引数は box blur の回数で、省略すると 3 回です。

```cpp
#include "gaussian_blur.h"

cv::Mat3b src, dst;
gaussian_blur<int>(src, dst, 20.0);
gaussian_blur<int, 4>(src, dst, 20.0);
gaussian_blur<int>(src, dst, 20.0, Shape::spline);
gaussian_blur_cuda<int>(src, dst, 20.0);   // gaussian_blur_cuda.h、3 チャンネルのみ

#include "splat_blur.h"

cv::Mat1f sigma;                           // 画素ごとに 0〜100
splat_blur(src, sigma, dst);
splat_blur_cuda(src, sigma, dst);          // splat_blur_cuda.h、3 チャンネルのみ
```

累積和（計算の途中で足していく値）の型は、画像の型と sigma に合わせて選びます。普通の 8 ビット画像なら、box 3 回で sigma 100 くらいまで `int` で足ります。整数の画像では、使いたい sigma が下の表の上限に収まる型にします。float の画像では `double` が正確です。GPU で `double` が遅いときのために、float を 2 つ使う `SplitFloat` があります。`float` は丸め誤差がたまるので、使ってよい条件を[精度](#float-の累積和)で確かめてください。

| 画像 | 累積和 | sigma の上限（2 回 / 3 回 / 4 回） | 2 次スプライン |
|---|---|---|---|
| uint8 | `int` | 1184 / 101 / 31 | 28 |
| uint8 | `long long` | 5629 / 287 / 67 | 61 |
| uint16 | `long long` | 1406 / 113 / 33 | 31 |
| float | `double` | なし | なし |
| float | `SplitFloat`（CUDA のみ） | なし。ただし[精度](#精度)を参照 | 同左 |
| float | `float` | なし。ただし[精度](#精度)を参照 | 同左 |

整数の累積和に誤差はありません（CUDA 版の uint16 だけは、[途中で一度丸めます](#gpu-版)）。上限は、計算の終わりの値が型に収まるかどうかで決まり、超える sigma を渡すとエラーになります。

## しくみ

### box blur を重ねるとガウスぼかしになる

ガウスぼかしは、各画素を、その周りの画素の重み付き平均に置き換える処理です。重みは中心が一番大きく、離れるほどガウス関数の形で小さくなります。この重みの並びをカーネルと呼び、その広がりを sigma で決めます。縦のぼかしと横のぼかしに分けて計算できますが、それでも sigma 20 なら縦横それぞれ 120 画素ほどを平均するので、sigma が大きいほど時間がかかります。

そこで、重みがすべて同じ、ただの平均を使います。これが box blur です。中心極限定理により、box blur を繰り返すとガウスぼかしに近づきます [3]。

中心極限定理は、ばらばらに決まる値をいくつも足すと、合計の分布が正規分布（ガウス関数）に近づくという定理です。サイコロ 1 個の目はどれも同じ確率でも、3 個の合計は真ん中が出やすい釣り鐘形になります。幅 3 の box blur では、ある画素の値は、自分と両隣の 3 つの平均に 1/3 ずつ使われます。言いかえると、値を左隣、その場、右隣に 1/3 ずつ配る処理です。3 回繰り返すと、値の移動先は「-1、0、+1 のどれか」を 3 回足した合計になり、サイコロと同じ理由で釣り鐘形に広がります。

下の図は、box blur を 1〜4 回重ねたカーネル（青）とガウス関数（破線）です。実用上は 3 回程度で十分です。

![box blur を 1〜4 回かけたカーネル](docs/kernel.png)

sigma は box の幅で調整します。3 回重ねるなら、幅は sigma の約 2 倍です。sigma 20 では、幅 39 と 41 の box を組み合わせます。

### 差分と累積和で box blur を計算する

box blur は、平均を取る範囲（窓）がどれだけ広くても、同じ手間で計算できます。横 1 列の画素で、窓の幅を 3 として、その画素と左の 2 画素の合計を求めてみます。

```
入力          5   2   7   4   1   3
窓の合計      5   7  14  13  12   8
```

たとえば 14 は 5 + 2 + 7、次の 13 は 2 + 7 + 4 です。窓が 1 つ右に動いたとき、変わるのは、4 が入って 5 が出ることだけです。だから毎回 3 つを足し直さなくても、前の合計に「入る値 - 出る値」を足せば済みます。

```
差分          5   2   7  -1  -1  -4     入る値 - 出る値（3 つ左の値。なければ 0）
累積和        5   7  14  13  12   8     差分を左から順に足していったもの
```

累積和は、窓の合計と同じになりました。これを 3 で割れば平均です。必要なのは 1 画素につき引き算と足し算が 1 回ずつで、窓の幅が 41 になっても、出る値が 41 個左になるだけで手間は変わりません。この例の窓は左に寄っていますが、実際には読む位置をずらして、窓の中央を合わせています。

### 3 回分をまとめる

box blur を 3 回重ねるなら、差分と累積和も 3 回ずつです。ここで、差分を先に 3 回とも済ませ、後から累積和を 3 回取っても、結果は変わりません [1]、[4]。どちらも値をずらして足し引きするだけなので、掛け算のように順番を入れ替えられます。

1 つの画素だけが 1 で、ほかは 0 の画像で見てみます。どの画素も同じ形に広がり、画像全体の結果はその足し合わせなので、1 画素の広がり方を見れば十分です。窓の幅は 3 です。

```
入力          1   0   0   0   0   0   0   0   0   0
差分 1 回     1   0   0  -1   0   0   0   0   0   0
差分 2 回     1   0   0  -2   0   0   1   0   0   0
差分 3 回     1   0   0  -3   0   0   3   0   0  -1
累積和 1 回   1   1   1  -2  -2  -2   1   1   1   0
累積和 2 回   1   2   3   1  -1  -3  -2  -1   0   0
累積和 3 回   1   3   6   7   6   3   1   0   0   0
```

一番下の行を 27（3 x 3 x 3）で割ると、box blur を 3 回重ねたカーネルです。1, 3, 6, 7, 6, 3, 1 は、-1、0、+1 を 3 回足した合計が -3〜+3 になる場合の数で、確かに釣り鐘形です。

「差分 3 回」の行には、1, -3, 3, -1 の 4 つしか残っていません。「窓の幅だけ右にずらす」ことを x と書けば、差分 1 回は 1 - x で、これは (1 - x)³ を展開した係数です。つまり差分を 3 回取る代わりに、画素ごとに 4 か所の値を読んで、この 4 つの重みで足し合わせれば済みます。あとは累積和を 3 回取るだけです。この 4 か所を**タップ**と呼びます。sigma を大きくしても、タップの間隔が広がるだけで数は増えないので、計算時間も増えません。

タップが 4 か所なのは、3 つの box の幅が同じ場合です。sigma 20 の 39 と 41 のように違う幅を混ぜると 6 か所になりますが、sigma とともに増え続けることはありません。

### 画像全体を 1 行ずつ処理する

画像では、この計算を縦方向と横方向に 1 度ずつ行います。縦を画像全体で済ませてから横に移ると、大きな中間画像が要り、メモリーの読み書きに時間を取られます。そこで `gaussian_blur` は、出力の 1 行ごとに縦と横の両方を済ませます。

```
入力の 4 行  →  縦の累積和（3 行分）  →  縦にぼけた 1 行  →  横の差分と累積和  →  出力の 1 行
```

縦の計算は、上の例の 1 画素を、画像の 1 行に置き換えたものです。縦のタップの位置にある 4 行（sigma 20 なら約 40 行ずつ離れています）を 1, -3, 3, -1 の重みで足し、その結果で縦の累積和を更新すると、縦にぼけた行が 1 本できます。横の計算はその行の中だけで済みます。

次の行に持ち越すのは縦の累積和 3 行分だけです。これは CPU のキャッシュ（小さいけれど速いメモリー）に収まります。

画像の端では、カーネルの一部が画像の外に出ます。外の画素は計算に入れず、内側に入った分の重みで割っています。

### 2 次スプライン

2 次スプラインは、box 3 回の代わりに使えて、もっとガウス関数に近いカーネルです。

上の表を見ると、累積和を 1 回取った行は階段、2 回で折れ線、3 回で放物線（2 次関数）をつないだ曲線になっています。多項式をつないだこのような曲線をスプラインと呼びます。box 3 回も 2 次のスプラインの 1 つですが、タップの位置と重みを変えれば、ほかの形も作れます。K. Imajo（今城健太郎）[10] は、ガウス関数にもっと近くなる組み合わせを示しました。次の表は、カーネルの中央を 0 としたタップの位置です。box は幅 6 の場合です。

| | タップの位置 | 重み |
|---|---|---|
| box 3 回 | -9, -3, 3, 9 | 1, -3, 3, -1 |
| 2 次スプライン | -11, -3, 3, 11 | 3, -11, 11, -3 |

実際には、これを sigma に合わせて拡大します。タップが 4 つで累積和が 3 回なのは box 3 回と同じなので、手間も変わりません。`Shape::spline`（コマンドラインでは `--spline`）で使えます。

sigma 20 以上では、最大誤差が box 3 回の半分以下になります（[精度](#精度)）。時間は box 3 回とほぼ同じです（[速度](#速度)）。一方、重みが大きいぶん累積和の値も大きくなるので、整数の型に収まる sigma の上限は下がります。sigma が 5 より小さいときは、box のほうが正確なことも多いです。

このプログラムで使えるカーネルをまとめると、次の表になります。

| カーネル | 次数 | タップ数 | 累積和 |
|---|---|---|---|
| box 2 回 | 1 次 | 3 | 2 回 |
| box 3 回 | 2 次 | 4 | 3 回 |
| box 4 回 | 3 次 | 5 | 4 回 |
| 2 次スプライン | 2 次 | 4 | 3 回 |

「次数」は、つないでいる多項式の次数です。box のタップ数は、幅がすべて同じときの値です。

### GPU 版

この節は、CUDA のコードを読む人向けです。

計算の中身は CPU 版と同じですが、たくさんのスレッドで分担できるように手順を変えています。まず、横のぼかしを 1 回の起動（CUDA の関数の呼び出し）で済ませ、結果を縦横を入れ替えて書き出します。同じ関数をもう 1 回起動すると、今度は元の縦方向がぼけて、画像の向きも元に戻ります。

累積和は左から順に足していく計算なので、そのままでは 1 行に 1 スレッドしか使えません。高さ 1080 の画像なら 1080 スレッドで、GPU の性能を使い切れません。そこで、1 行をワープ（一緒に動く 32 スレッドの組）1 つで受け持ち、隣り合う 32 画素の累積和を一度に求めます [21]、[22]。まず全員が 1 つ左のスレッドの値を足し、次に 2 つ左、4 つ左と、距離を倍にしながら足していきます。8 スレッドの例です。

```
入力                5   2   7   4   1   3   6   2
1 つ左の値を足す    5   7   9  11   5   4   9   8
2 つ左の値を足す    5   7  14  18  14  15  14  12
4 つ左の値を足す    5   7  14  18  19  22  28  30
```

3 回足すと、8 画素の累積和になりました。32 スレッドなら 5 回です。隣のスレッドの値は、メモリーを通さずにシャッフル命令（`__shfl_up_sync`）で受け取ります。32 画素が終わったら、右端のスレッドの値を全員が受け取り、続きの 32 画素に進みます。box 3 回なら、これを 3 回分重ねて行います。

整数の累積和では、1 行を端から端まで続けて計算します。float では、長く足し続けると丸め誤差がたまるので、行を 128 画素ずつの区間に切り、区間ごとに別のワープが 0 から足し始めます。ただし途中の区間から始めるには、そこまでの累積和が必要なので、区間の少し手前から計算を始めます（助走）。[3 回分をまとめる](#3-回分をまとめる)の表で、最後のタップ（-1）から右は、累積和が 3 行とも 0 です。つまり、カーネルの幅より遠くの画素の影響は残りません。だから、カーネルの幅だけ手前から始めれば、区間の先頭では正しい累積和になっています。box 3 回ならこの幅は sigma の約 6 倍なので、float では sigma が大きいほど時間がかかります。

1 回目の結果を書き出す画像は、1 色 32 ビットにしています。GPU では計算よりメモリーの読み書きに時間がかかることが多く、64 ビットにすると遅くなるためです。uint16 の画像では累積和が 32 ビットに収まらないことがあるので、収まるように 2 の累乗で割り、四捨五入して書き出します。この丸めで最後の結果が変わる画素はごくわずかで、差は 1 階調です。

float の画像には double の累積和が正確ですが、多くの GPU では遅くなります。代わりに float を 2 つ使う `SplitFloat` も選べます。GPU Gems 3 [20] にある方法で、画素の値を 1/256 の倍数と残りに分けて、別々に足していきます。

double の足し算は遅いので、ワープで分担すると、足す回数が増えるぶん損をします。そのため double だけは、128 画素の区間ごとに 1 スレッドを使います。sigma が小さければ助走をし、大きければ**受け渡し**をします。受け渡しは、先に区間ごとの累積和を別々に求めておき、前の区間から順に引き継いで正しい値に直す方法です [16]。画像を 2 度読むことになりますが、時間は sigma によりません。

どの方法を使うかは、`gaussian_blur_cuda` の引数 `Scan` で指定することもできます。

## 画素ごとに sigma を変える（splat）

`splat_blur` は、画素ごとに違う大きさでぼかす関数です。画素の値を、その画素の sigma で周囲にばらまくので、splat と呼ばれます。画像のほかに、画素ごとの sigma を入れた画像（sigma マップ）を渡します。デプスマップから sigma を決めれば、簡単な被写界深度の表現になります。

| 入力 | デプスマップ | splat した結果 |
|---|---|---|
| ![](sample/C_input.png) | ![](sample/C_depth.png) | ![](sample/C_dof.jpg) |
| ![](sample/D_input.png) | ![](sample/D_depth.png) | ![](sample/D_dof.jpg) |

この 2 枚は、次のコマンドで作りました。

```sh
./blur sample/C_input.png C.jpg --sigma=50 --depth=sample/C_depth.png --focus=0.55 --spline
./blur sample/D_input.png D.jpg --sigma=100 --depth=sample/D_depth.png --focus=0.64 --spline
```

### splat と gather

splat では、入力の画素が値を周囲にばらまきます。レンズのボケも、光がこの向きに広がってできます。逆に、出力の画素ごとに周囲の値を集める方法（gather）もよく使われますが、ピントの合った物の縁に、その物の色がにじみます。

![入力、デプスマップ、gather、splat](docs/splat.png)

この例では、手前の大きな球にピントが合っています。gather だと、球のすぐ外にある背景の画素が球の色まで拾ってしまい、紫色の縁が出ます。splat では、球の画素は広がらないので縁は出ません。ただし、手前の物が奥の物を隠すこと（遮蔽）は計算していないため、背景の光が球の輪郭に少しかぶります。本格的な DoF に使うには、そこを別に処理する必要があります。

### 計算の手順

`splat_blur` の計算は、T. J. Kosloff らの方法 [23] です。[しくみ](#3-回分をまとめる)の表では、1 つの画素が 4 つのタップに分かれ、累積和で広がりました。これをそのまま使います。画素ごとに、縦 4 x 横 4 個のタップをバッファーに足しておき、最後に横と縦に 3 回ずつ累積和を取ります。重みにも同じ計算をして、最後に割ります。カーネルは Imajo の 2 次スプライン [10] か box 3 回で、box の幅が混ざるとタップは 6 x 6 個になります。

累積和には、画像の型によらず 64 ビット整数を使います。[23] でも勧められているとおり、整数なら足し算で誤差が出ません。途中でオーバーフローしても、符号なし整数は 0 に戻って数え続けるだけなので、最後の値が型に収まっていれば結果は合います [1]、[20]。画素の値を整数に直すときの誤差は、最大値の 1/1000 以下です。

sigma は 0〜100 の範囲で、1/4 刻みです。スプラインの場合、約 29 を超えると選べる sigma がまばらになり（間隔は最大で 1 ほど）、一番近いものを使います。

CPU 版のバッファーは、書き込み途中の行の分だけです。GPU 版は全画素のタップをアトミック加算で一度に足します。

## 速度

sigma を変えて、1920 x 1080、3 チャンネルの画像をぼかす時間を測りました。何回か測ったうちの一番短い時間です。

CPU では、sigma を大きくしても時間はほとんど変わりません。GPU では、累積和が整数なら、sigma を 1 から 100 にしても約 1.4 倍にしかなりません。double は sigma 20 くらいで頭打ちになり、float と float 2 つは sigma とともに増えていきます。

![sigma と計算時間](docs/benchmark.png)

縦軸は対数です。太い線は、普段使うのに向いている box 3 回と 2 次スプラインです。破線は参考に載せました。`cv::GaussianBlur` と NPP のガウスは、sigma が大きいと遅すぎるので、途中からグラフの外に出ます。

測定した環境です。

| | |
|---|---|
| CPU | AMD Ryzen 9 9950X3D2 |
| メモリー | DDR5-5600、48 GB x 4 |
| GPU | NVIDIA RTX A6000（48 GB）、ドライバー 621.40 |
| CPU 版 | WSL2 の Ubuntu 24.04（Windows 11）、g++ 13.3 `-O3 -march=native`、OpenCV 4.6.0 |
| CUDA 版 | Windows 11、CUDA 11.6、Visual Studio 2022（MSVC 19.44）、OpenCV 4.5.1 |

### `gaussian_blur`

CPU、sigma 20 の場合です。OpenCV も含めて 1 スレッドで動かしています。

| 画像 | 累積和 | 2 回 | 3 回 | 4 回 | 2 次スプライン | `cv::blur` を 3 回 | `cv::GaussianBlur` |
|---|---|---|---|---|---|---|---|
| uint8 | int32 | 2.9 ms | 3.2 ms | 5.0 ms | 2.9 ms | 6.2 ms | 66.0 ms |
| uint16 | int64 | 3.9 ms | 4.7 ms | 6.4 ms | 4.3 ms | 6.4 ms | 189.3 ms |
| float | float | 3.5 ms | 4.4 ms | 5.8 ms | 4.2 ms | 12.7 ms | 121.5 ms |
| float | double | 4.7 ms | 5.9 ms | 7.7 ms | 5.3 ms | 13.4 ms | 122.4 ms |

「`cv::blur` を 3 回」は、OpenCV の box blur を画像全体に 3 回かけたものです。sigma がごく小さければ `cv::GaussianBlur` のほうが速くなります。

`cv::blur` は手書きの SIMD ですが、このプログラムはベクトル化をコンパイラーに任せているので、コンパイラーによって速さがかなり変わります。MSVC でビルドすると、uint8、sigma 20 で約 20 ms かかります。

CUDA、sigma 20 の場合です。メモリーの確保と転送は含みません。

| 画像 | 累積和 | 2 回 | 3 回 | 4 回 | 2 次スプライン | NPP の box を 3 回 | NPP のガウス |
|---|---|---|---|---|---|---|---|
| uint8 | int32 | 0.21 ms | 0.24 ms | 0.30 ms | 0.24 ms | 0.98 ms | 59.5 ms |
| uint16 | int64 | 0.26 ms | 0.35 ms | 0.39 ms | 0.31 ms | 1.02 ms | 114.3 ms |
| float | float | 0.40 ms | 0.39 ms | 0.40 ms | 0.38 ms | 1.02 ms | 103.3 ms |
| float | float 2 つ | 0.34 ms | 0.47 ms | 0.68 ms | 0.47 ms | 1.02 ms | 103.9 ms |
| float | double | 1.29 ms | 1.98 ms | 2.92 ms | 1.96 ms | 1.02 ms | 103.0 ms |

右の 2 列は、CUDA Toolkit に入っている画像処理ライブラリー NPP のフィルターです。時間の目安として載せました。画像の外は端の画素を延ばして計算するので、画像の端の近くでは結果が違います。

- 「NPP の box を 3 回」は `nppiFilterBoxBorder` です。縦横を 1 回で処理すると時間が box の面積に比例して増えるので、縦と横に分けて呼んでいます。整数の画像で sigma が 2 くらいまでなら `gaussian_blur_cuda` より少し速いのですが、時間は sigma にほぼ比例して増えます。double の累積和と比べると、sigma 20 でもまだ NPP のほうが速く、35 くらいで並びます。
- 「NPP のガウス」は `nppiFilterGaussAdvancedBorder` で、重みは `cv::GaussianBlur` と同じです。ごく小さい sigma では一番速く、sigma が大きくなると急に遅くなります。

カーネルが小さければ、差分や累積和を使わない普通の畳み込み（縦横に分離したもの）も高速です。比較用に書いた `convolution_cuda` は、sigma 5 で `gaussian_blur_cuda` と同じくらいの速さでした。

### `splat_blur`

単位は ms です。uint8 の値ですが、float でもほとんど変わりません。「場所で変わる」は、sigma を 0 から表の値までなめらかに変えた画像です。

| | カーネル | sigma | 5 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|
| CPU | 2 次スプライン | 一定 | 30 | 31 | 33 | 58 |
| CPU | 2 次スプライン | 場所で変わる | 30 | 33 | 46 | 78 |
| CPU | box 3 回 | 一定 | 44 | 44 | 49 | 68 |
| CPU | box 3 回 | 場所で変わる | 40 | 47 | 65 | 117 |
| CUDA | 2 次スプライン | 一定 | 3.1 | 3.2 | 3.3 | 3.3 |
| CUDA | 2 次スプライン | 場所で変わる | 3.1 | 3.2 | 3.9 | 5.0 |
| CUDA | box 3 回 | 一定 | 6.0 | 6.0 | 5.8 | 5.8 |
| CUDA | box 3 回 | 場所で変わる | 5.2 | 5.4 | 6.4 | 8.4 |

1 画素につき、離れた 16 か所以上に書き込むので、sigma が一定のぼかしよりは遅くなります。

## 精度

誤差には 2 種類あります。box blur やスプラインで近似することによる差と、float で累積和を取るときの丸め誤差です。

### ガウスぼかしとの差

box blur の繰り返しもスプラインも近似なので、厳密なガウスぼかしとは少し差があります。サンプル画像で測った差が次の表です。表の値は 0〜255 の階調で、「平均 / 最大」の順です。double の累積和で計算し、uint8 に丸める前の値を比べています。

| sigma | 2 回 | 3 回 | 4 回 | 2 次スプライン |
|---|---|---|---|---|
| 5 | 0.18 / 7.1 | 0.24 / 7.3 | 0.07 / 2.4 | 0.19 / 5.3 |
| 20 | 0.33 / 5.0 | 0.24 / 3.8 | 0.13 / 2.1 | 0.09 / 1.3 |
| 60 | 0.45 / 4.1 | 0.29 / 2.6 | 0.20 / 1.9 | 0.16 / 1.0 |

box の幅は奇数しか取れないので、実際の sigma は指定した値から少しずれます。3 回の場合、sigma 10 以上なら最大 1.7 %、5 以上なら 3.3 % ですが、1 の近くでは 16 % もずれることがあります。そのくらい小さいぼかしは、普通の畳み込みで計算したほうがよいです。

### float の累積和

float で累積和を重ねると、丸め誤差がたまっていきます。次の表は、0〜1 のノイズ画像（1920 x 1080）での最大誤差です。8 ビット画像の 1 階調は 0.004 に当たります。

| | sigma | 2 回 | 3 回 | 4 回 |
|---|---|---|---|---|
| CPU | 5 | 0.00005 | 0.007 | **1.2** |
| CPU | 20 | 0.00002 | 0.0007 | 0.02 |
| CUDA | 5 | 0.000001 | 0.00002 | 0.0002 |
| CUDA | 20 | 0.0000005 | 0.000002 | 0.000009 |
| CUDA、float 2 つ | 5 | 0.0000001 | 0.0000001 | 0.0000001 |
| CUDA、float 2 つ | 20 | 0.0000001 | 0.0000001 | 0.0000002 |

CPU で float の累積和を使えるのは、2 回の場合か、3 回で sigma が 10 以上の場合くらいです。GPU では 128 画素の区間ごとに累積和をやり直すので、誤差はずっと小さくなります。float 2 つで 3 回までなら、sigma 20 くらいまでは double の誤差（0.0000001）と変わりません。

画像が大きいときや、極端に明るい画素があるときは、誤差も大きくなります。2 次スプラインの丸め誤差は、box 3 回と同じくらいです。

## 文献の手法との比較

box blur を重ねる計算方法は、文献にいくつもあります。どれも結果は同じで、違うのは計算の順序とメモリーの使い方です。`gaussian_blur` で使う方法を選ぶために、代表的なものを実装して比べました。参考に、普通の畳み込みも測っています。

コードは文献の説明をもとに書き起こしたもので、著者の実装ではありません。計算時間も著者の測定とは別のものです。box blur の手法は幅と端の処理をそろえてあるので、整数の累積和なら全ビットが一致します。

| 手法 | 出典 | 考え方 | コード |
|---|---|---|---|
| 1 回ずつ | [2]、[3] | 画像全体に、box を 1 つずつ順にかける。 | `separate_passes` |
| 繰り返し積分 | [4]、[5] | 画像を縦横に N 回ずつ積分し、画素ごとに数点を読む。 | `repeated_integration` |
| リングバッファー | [11]、[12] | 1 行ごとにすべての回を済ませる。box ごとに、直近の入力をリングバッファーに持つ。 | `ring_buffers` |
| **差分と累積和** | [1]、[4]、[14] | 全部の box の差分を数点のタップにまとめ、box ごとに累積和を 1 度取る。リングバッファーは要らない。 | `gaussian_blur` |
| 1 回ずつ起動（GPU） | [2]、[3] | box と方向ごとに GPU カーネルを 1 回起動し、1 行に 1 スレッドを使う。 | `separate_launches_cuda` |
| 差分と累積和、助走（GPU） | [1]、[4] | 区間ごとに 1 スレッド。正確な累積和になるだけ、区間の手前から始める。 | `gaussian_blur_cuda`、`Scan::warm_up` |
| 差分と累積和、受け渡し（GPU） | [16] | 区間ごとに 1 スレッド。先に区間ごとの累積和を求め、次の区間へ渡す。 | `gaussian_blur_cuda`、`Scan::carry` |
| **差分と累積和、ワープ**（GPU） | [1]、[4]、[21]、[22] | 1 行に 1 ワープ。32 スレッドで 32 画素の累積和を一度に求める。 | `gaussian_blur_cuda`、`Scan::warp` |
| 普通の畳み込み（GPU） | | 比較用。カーネルは同じ。 | `convolution_cuda` |

区間の手前から助走する方法は、探した範囲では出典が見つかりませんでした。[1] と [4] は、差分と累積和の部分の出典です。Imajo [10] の元の方法は繰り返し積分と同じ形で、1 画素につき縦 4 x 横 4 の 16 点を読みます。`gaussian_blur` ではタップだけを使い、box と同じ 1 行ずつの処理にしました。

1920 x 1080、uint8、3 チャンネルの画像に box blur を 3 回かけたときの時間（ms）です。`make compare` で測れます。

| | 手法 | sigma 5 | sigma 20 | sigma 50 | sigma 100 | 差 |
|---|---|---|---|---|---|---|
| CPU | 1 回ずつ | 23.7 | 25.7 | 31.1 | 38.1 | 0 |
| CPU | 繰り返し積分 | 61.0 | 62.9 | 70.0 | 77.7 | 0 |
| CPU | リングバッファー | 11.0 | 10.9 | 12.5 | 12.9 | 0 |
| CPU | **差分と累積和（`gaussian_blur`）** | 3.4 | 3.4 | 3.4 | 3.9 | 0 |
| CUDA | 普通の畳み込み | 0.25 | 0.88 | 2.12 | 3.95 | 1 |
| CUDA | 1 回ずつ起動 | 5.90 | 5.86 | 7.23 | 8.40 | 0 |
| CUDA | 差分と累積和、助走 | 0.36 | 0.50 | 0.69 | 1.02 | 0 |
| CUDA | 差分と累積和、受け渡し | 0.64 | 0.73 | 0.77 | 0.77 | 0 |
| CUDA | **差分と累積和、ワープ（`gaussian_blur_cuda`）** | 0.23 | 0.23 | 0.32 | 0.34 | 0 |

右端は `gaussian_blur` との差の最大値です（0〜255 の階調）。普通の畳み込みだけは float の重みで計算しているので、1 ずれる画素があります。`gaussian_blur_cuda` は、普段はワープの方法を使い、double の累積和のときだけ、sigma に応じて助走と受け渡しを切り替えます。

CPU の時間は g++ でビルドした場合です。MSVC では順位が変わり、uint8、sigma 20 で、リングバッファー（約 17 ms）が差分と累積和（約 20 ms）より速くなりました。

### 文献の記述と比べた結果

文献に書かれていることが、この実装でも成り立つかを確かめました。

| 文献の記述 | 出典 | ここでの結果 |
|---|---|---|
| box blur を繰り返すとガウスぼかしに近づく。 | [3]、[7] | そのとおり（[精度](#精度)）。 |
| 差分と積分は分けて計算でき、同じぼかしになる。 | [1]、[4] | 整数では全ビットが一致した。 |
| 同じ 4 点のタップでも、box 3 回とは違う重みにすると、ガウス関数にさらに近づく（誤差は約 2 %）。 | [10] | 1.8 % だった。同じ幅の box 3 回だと 2.9 %。 |
| 計算時間は sigma によらない。 | [2]、[4] | CPU ではほぼ一定。GPU では、sigma 5 から 100 で、ワープが約 1.5 倍、受け渡しが約 1.2 倍、助走が約 2.8 倍になった。 |
| 画像全体を何度も処理すると遅く、1 行ごとにすべての回を済ませると速い。 | [11]、[12] | sigma 20 で 約 2.4 倍速くなった。 |
| ブロックの間で累積和を渡すと、GPU の累積和が速くなる。 | [16] | 速くなる。ただし助走より速いのは sigma が 50 を超えてからで、整数ではワープの方法が一番速かった。 |
| GPU では、カーネルが大きいときだけ累積和が有利になる。 | [18] | この GPU では、sigma が 5 を超えると有利になった。 |
| splat の時間はカーネルの大きさによらず、sigma が一定なら gather と同じ結果になる。 | [23] | 結果は一致した。時間は GPU ではほぼ一定。CPU では、大きな sigma が場所によって変わるとキャッシュから溢れて遅くなる。 |

表の 1.8 % と 2.9 % は、正規化した 1 次元カーネルの差の絶対値を合計したもので、比べるガウス関数の sigma は一番よく合う値にしました。sigma をより正確に合わせる方法 [8] は試していません。

## 参考文献

本文で引いた文献と、関連する文献です。

### 起源

- **[1]** E. B. Hogenauer, [*An economical class of digital filters for decimation and interpolation*](https://doi.org/10.1109/TASSP.1981.1163535), IEEE Trans. ASSP 29(2), 1981.
  累積和 N 段と差分 N 段を直列につないだ「CIC フィルター」。このプログラムと同じ構造を、1 次元の信号に使ったものです。
- **[2]** M. J. McDonnell, [*Box-filtering techniques*](https://doi.org/10.1016/S0146-664X(81)80009-3), Computer Graphics and Image Processing 17(1), 1981.
  累積和による高速な box blur と、それを組み合わせて別の形のぼかしを作る方法です。
- **[3]** W. M. Wells III, [*Efficient synthesis of Gaussian filters by cascaded uniform filters*](https://doi.org/10.1109/TPAMI.1986.4767776), IEEE Trans. PAMI 8(2), 1986.
  中心極限定理をもとに、box blur の繰り返しでガウスぼかしを作る、代表的な文献です。
- **[4]** P. S. Heckbert, [*Filtering by repeated integration*](https://doi.org/10.1145/15886.15921), SIGGRAPH 1986.
  画像を N 回積分し、数点を読むだけでぼかします。K. Perlin（SIGGRAPH 1985 のコース資料）と次の論文も、独立に同じ考えに至っています。
- **[5]** L. A. Ferrari, P. V. Sankar, J. Sklansky, S. Leeman, [*Efficient two-dimensional filters using B-spline functions*](https://doi.org/10.1016/0734-189X(86)90024-1), Computer Vision, Graphics, and Image Processing 35, 1986.
  box の繰り返しを B-spline として扱っています。

### 精度

- **[6]** R. Rau, J. H. McClellan, [*Efficient approximation of Gaussian filters*](https://doi.org/10.1109/78.554310), IEEE Trans. Signal Processing 45(2), 1997.
- **[7]** P. Kovesi, [*Fast almost-Gaussian filtering*](https://doi.org/10.1109/DICTA.2010.30), DICTA 2010.
  2 種類の奇数幅の box を混ぜて、sigma を合わせます。このプログラムと同じ方法です。
- **[8]** P. Gwosdek, S. Grewenig, A. Bruhn, J. Weickert, [*Theoretical foundations of Gaussian convolution by extended box filtering*](https://doi.org/10.1007/978-3-642-24785-9_38), SSVM 2011.
  box の両端に小数の重みを付け、sigma を正確に合わせます。
- **[9]** P. Getreuer, [*A survey of Gaussian convolution algorithms*](https://doi.org/10.5201/ipol.2013.87), Image Processing On Line 3, 2013.
  多くの方法を比べたもので、コードもあります。
- **[10]** K. Imajo（今城健太郎）, *Fast Gaussian filtering algorithm using splines*, ICPR 2012（[発表資料](https://storage.googleapis.com/imoz-jp/slides/121112_icpr.pdf)、[いもす法の解説](https://imoz.jp/algorithms/imos_method.html)）.
  box の繰り返しに限らず、任意のスプラインを差分と累積和で計算します。タップ数は box と同じで、ガウス関数により近くなる重みを使います。

### すべての回をまとめる方法、キャッシュ、GPU

- **[11]** F. Giesen, *Fast blurs* [1](https://fgiesen.wordpress.com/2012/07/30/fast-blurs-1/)、[2](https://fgiesen.wordpress.com/2012/08/01/fast-blurs-2/)、ブログ、2012.
  縦のぼかしがキャッシュに乗らない理由と、行ごとにすべての回を済ませる方法の解説です。コメント欄には、すべての回をまとめて数点のタップにする式があります。
- **[12]** Skia, [`SkBlurEngine.cpp`](https://skia.googlesource.com/skia/+/HEAD/src/core/SkBlurEngine.cpp).
  box blur 3 回を 1 パスにまとめ、box の幅のリングバッファー 3 本で処理します。
- **[13]** J. A. Robinson, [*Efficient Gaussian filtering using cascaded prefix sums*](https://doi.org/10.1109/ICIP.2012.6466809), ICIP 2012.
  box フィルターの繰り返しを 1 パスで計算します。
- **[14]** M.-C. Tsai, P. K. Baheti, M. R. Chari, R. Krishnamoorthi, [*Fast repeated integral images*](https://patents.google.com/patent/US9036937B2/en), 米国特許 9036937（Qualcomm）、2011 年出願.
  累積和と差分をまとめ、縦横 1 パスずつにしてメモリーの読み書きを減らします。
- **[15]** N. Fukushima et al., [*Efficient computational scheduling of box and Gaussian FIR filtering for CPU microarchitecture*](https://doi.org/10.23919/APSIPA.2018.8659674), APSIPA ASC 2018.
  1 回の box blur について、キャッシュを生かす計算順を調べています。
- **[16]** D. Nehab, A. Maximo, R. S. Lima, H. Hoppe, [*GPU-efficient recursive filtering and summed-area tables*](https://doi.org/10.1145/2070781.2024210), SIGGRAPH Asia 2011.
  GPU の累積和をブロックに分け、メモリーアクセスを減らします。ブロックの間で累積和を渡すので、助走が要りません。
- **[17]** G. Chaurasia et al., [*Compiling high performance recursive filters*](https://doi.org/10.1145/2790060.2790063), HPG 2015.
  再帰フィルターをまとめ、GPU 用にタイル分割するコンパイラーです。
- **[18]** Intel, [*An investigation of fast real-time GPU-based image blur algorithms*](https://www.intel.com/content/www/us/en/developer/articles/technical/an-investigation-of-fast-real-time-gpu-based-image-blur-algorithms.html), 2014.
  コンピュートシェーダーでの box blur の繰り返しを、他のぼかしと比べています。
- **[19]** B. Fraboni, [*FastGaussianBlur*](https://github.com/bfraboni/FastGaussianBlur).
  キャッシュのために画像をブロック単位で転置する C++ の実装です。
- **[20]** A. Lauritzen, [*Summed-area variance shadow maps*](https://developer.nvidia.com/gpugems/gpugems3/part-ii-light-and-shadows/chapter-8-summed-area-variance-shadow-maps), GPU Gems 3, 第 8 章, 2007.
  ぼかしではなく、影の描画に使う累積和です。精度を保つために、値を float 2 つに分ける方法と、整数で計算してオーバーフローを許す方法を使っています。
- **[21]** M. Harris, S. Sengupta, J. D. Owens, [*Parallel prefix sum (scan) with CUDA*](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda), GPU Gems 3, 第 39 章, 2007.
  GPU で累積和を並列に計算する方法の解説です。距離を倍にしながら足す方法から始めて、足し算の回数を減らす方法へ進みます。
- **[22]** S. Sengupta, M. Harris, M. Garland, [*Efficient parallel scan algorithms for GPUs*](https://research.nvidia.com/publication/2008-12_efficient-parallel-scan-algorithms-gpus), NVIDIA technical report NVR-2008-003, 2008.
  ワープの 32 スレッドで累積和を取る方法を、全体の累積和の部品として使っています。

### Splat

- **[23]** T. J. Kosloff, J. Hensley, B. A. Barsky, [*Fast filter spreading and its applications*](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2009/EECS-2009-54.html), technical report UCB/EECS-2009-54, 2009.
  Heckbert の繰り返し積分 [4] を逆の順に行い、画素ごとに違う大きさのカーネルを使います。
- **[24]** T. J. Kosloff, M. W. Tao, B. A. Barsky, [*Depth of field postprocessing for layered scenes using constant-time rectangle spreading*](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-187.html), technical report UCB/EECS-2008-187, 2008.
  長方形の splat で被写界深度を計算し、物の重なりはレイヤーに分けて扱います。
- **[25]** T. Leimkühler, H.-P. Seidel, T. Ritschel, [*Laplacian kernel splatting for efficient depth-of-field and motion blur synthesis or reconstruction*](https://doi.org/10.1145/3197517.3201379), SIGGRAPH 2018.
  任意のカーネルのラプラシアンを疎にして splat し、最後に積分します。
- **[26]** N. Chimitt, X. Zhang, Y. Chi, S. H. Chan, [*Scattering and gathering for spatially varying blurs*](https://arxiv.org/abs/2303.05687), 2023.
  splat と gather の使い分けを論じています。

## ライセンス

コードは [MIT ライセンス](LICENSE)です。商用でも自由に使えます。

**サンプル画像は再利用できません。** [`sample/`](sample/LICENSE.md) の画像と、それから作った `docs/splat.png` は MIT ライセンスの対象外で、著作権者がすべての権利を留保しています。このプログラムの紹介と動作確認のためだけに置いているものです。
