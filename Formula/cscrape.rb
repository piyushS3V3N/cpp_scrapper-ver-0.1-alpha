class Cscrape <Formula
  desc "C++20 web & regulatory document intelligence CLI with Metal GPU acceleration"
  homepage "https://github.com/piyushS3V3N/cpp_scrapper-ver-0.1-alpha"
  url "https://github.com/piyushS3V3N/cpp_scrapper-ver-0.1-alpha/archive/refs/tags/v0.2.0.tar.gz"
  head "https://github.com/piyushS3V3N/cpp_scrapper-ver-0.1-alpha.git", branch: "master"
  license "MIT"

  depends_on "cmake" => :build
  depends_on "pkgconf" => :build
  depends_on "curl"
  depends_on "libxml2"
  depends_on "sqlite"
  depends_on "zlib"
  depends_on "mlx" => :recommended

  def install
    args = std_cmake_args + %W[
      -DCMAKE_BUILD_TYPE=Release
      -DENABLE_SANITIZERS=OFF
      -DCSCRAPE_ENABLE_MLX=#{build.with?("mlx") ? "ON" : "OFF"}
    ]
    system "cmake", "-S", ".", "-B", "build", *args
    system "cmake", "--build", "build", "--parallel"
    system "cmake", "--install", "build"
  end

  test do
    assert_match "Usage:", shell_output("#{bin}/cscrape --help 2>&1")
    sample = testpath/"sample.txt"
    sample.write("1.1 NBFC Minimum Capital\nNBFC net owned fund shall be at least 10% CRAR.\n")
    out = shell_output("#{bin}/cscrape prefilter #{sample} --sectors NBFC --top-k 1")
    assert_match "NBFC", out
  end
end
