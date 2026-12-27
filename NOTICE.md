# Software and data notices

## CUDA-LIBSVM

The [BSD 3-Clause License](LICENSE) covers original v2 code, documentation and figures. The historical implementation, upstream libraries and source datasets retain their own terms.

## Acknowledgements

The [original CUDA-LIBSVM project](https://github.com/tpapaz/CUDA-LIBSVM/blob/e567d31391d51742e1d6fe6cadffa4f9557bd518/README.md#acknowledgements) acknowledged support for the [2011 research](https://repository.tudelft.nl/record/uuid:6716875f-5b40-4e7b-9f9d-24a85c02ee3b).

> This work was supported by the EU FP7 projects GLOCAL (FP7-248984) and WeKnowIt (FP7-215453)

## Dependencies

- **LIBSVM 3.37** by Chih-Chung Chang and Chih-Jen Lin. The build makes two formatting changes to copies of the [v337 sources](https://github.com/cjlin1/libsvm/tree/v337). The model writer prints support-vector features with up to 17 significant digits instead of eight. The bundled `svm-scale` prints scaled features with up to 17 significant digits instead of six. The solver, scaling arithmetic, file formats and `svm-predict` are unchanged. The binary package includes the full upstream copyright, redistribution conditions and disclaimer in `share/cuda_libsvm/LIBSVM-COPYRIGHT`. The source build retrieves a checksum-pinned archive containing that notice.
- **NVIDIA CUDA Runtime and cuBLAS** are dynamic dependencies supplied by the user. No driver, toolkit, CUDA runtime or cuBLAS binaries are included. See the [NVIDIA CUDA Toolkit license](https://docs.nvidia.com/cuda/eula/).
- **System runtimes** include the C and C++ libraries and OpenMP. Linux builds use GCC and libgomp. Windows builds use the x64 Microsoft Visual C++ and OpenMP runtimes. These shared libraries come from the host system.
- **Benchmark tools** use OpenBLAS, Python, Matplotlib, ThunderSVM and RAPIDS cuML for specific experiments. The packages do not bundle these dependencies.
- **Gisette** by I. Guyon, S. Gunn, A. Ben-Hur and G. Dror (2004), [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/170/gisette), [DOI 10.24432/C5HP5B](https://doi.org/10.24432/C5HP5B), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study uses stratified subsets and scaled features and records row identifiers, labels, scores, predictions and timings. The original feature files are separate downloads.

## Historical disclaimer

THIS SOFTWARE IS PROVIDED BY THE AUTHOR "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
