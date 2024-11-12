#include "Crustal.h"

#include <gmshfem/Domain.h>
#include <gmshfem/ScalarFunction.h>
#include <gmshfem/Message.h>
#include <fstream>

using namespace gmshfem;

namespace example
{
  function::ScalarFunction< double > OBS_Crustal::getInterpolation()
  {
    std::vector< double > data;
    std::string path = "/home/boris/Downloads/v.bin";
    std::ifstream file(path, std::ios::in | std::ios::binary);

    std::vector< double > xs(OBS_Crustal::nx), ys(OBS_Crustal::ny), zs(OBS_Crustal::nz);
    std::generate(xs.begin(), xs.end(), [i = 0]() mutable { return OBS_Crustal::h * i++; });
    std::generate(ys.begin(), ys.end(), [i = 0]() mutable { return OBS_Crustal::h * i++; });
    std::generate(zs.begin(), zs.end(), [i = 0]() mutable { return OBS_Crustal::h * i++; });

    // Hack to avoid problem at the boundaries
    xs[0] -= 1e-0;
    ys[0] -= 1e-0;
    zs[0] -= 1e-0;
    xs.back() += 1e-0;
    ys.back() += 1e-0;
    zs.back() += 1e-0 + 100;


    msg::print << "Z min and max " << zs.front() << " " << zs.back() << msg::endl;

    std::vector< std::vector< std::vector< double > > > values3D(OBS_Crustal::nx, std::vector< std::vector< double > >(OBS_Crustal::ny, std::vector< double >(OBS_Crustal::nz)));

    for(unsigned int i = 0; i < OBS_Crustal::nx; ++i) {
      for(unsigned int j = 0; j < OBS_Crustal::ny; ++j) {
        //for(unsigned int k = 0; k < OBS_Crustal::nz; ++k) {
        for(int k = OBS_Crustal::nz - 1; k >= 0; --k) {
          float thisNumber;
          file.read(reinterpret_cast< char * >(&thisNumber), sizeof(float));
          if(thisNumber < 1400)
            msg::print << "velocity: " << thisNumber << " at i " << i << ',' << j << ',' << k << msg::endl;
          values3D[i][j][k] = thisNumber;
        }
      }
    }
    gmshfem::msg::info << "Reading velocity model is done" << gmshfem::msg::endl; 

    return function::trilinearInterpolation< double >(std::move(xs), std::move(ys), std::move(zs), std::move(values3D));
  }

  OBS_Crustal &OBS_Crustal::instance()
  {
    if(!_instance)
      _instance = std::make_unique< OBS_Crustal >();
    return *_instance;
  }

  std::unique_ptr< example::OBS_Crustal > example::OBS_Crustal::_instance = nullptr;

  OBS_Crustal::OBS_Crustal()
  {
    std::vector< double > data;
    std::string path = "/home/boris/Downloads/v.bin";
    std::ifstream file(path, std::ios::in | std::ios::binary);

    std::vector< double > xs(OBS_Crustal::nx), ys(OBS_Crustal::ny), zs(OBS_Crustal::nz);
    std::generate(xs.begin(), xs.end(), [i = 0]() mutable { return OBS_Crustal::h * i++; });
    std::generate(ys.begin(), ys.end(), [i = 0]() mutable { return OBS_Crustal::h * i++; });
    std::generate(zs.begin(), zs.end(), [i = 0]() mutable { return OBS_Crustal::h * i++; });

    // Hack to avoid problem at the boundaries
    xs[0] -= 1e-0;
    ys[0] -= 1e-0;
    zs[0] -= 1e-0;
    xs.back() += 1e-0;
    ys.back() += 1e-0;
    zs.back() += 1e-0;

    std::vector< std::vector< std::vector< double > > > values3D(OBS_Crustal::nx, std::vector< std::vector< double > >(OBS_Crustal::ny, std::vector< double >(OBS_Crustal::nz)));

    for(unsigned int i = 0; i < OBS_Crustal::nx; ++i) {
      for(unsigned int j = 0; j < OBS_Crustal::ny; ++j) {
        //for(unsigned int k = 0; k < OBS_Crustal::nz; ++k) {
        for(int k = OBS_Crustal::nz - 1; k >= 0; --k) {
          float thisNumber;
          file.read(reinterpret_cast< char * >(&thisNumber), sizeof(float));
          if(thisNumber < 1400)
            msg::print << "velocity: " << thisNumber << " at i " << i << ',' << j << ',' << k << msg::endl;
          values3D[i][j][k] = thisNumber;
        }
      }
    }

    _data = std::move(values3D);

    _zAverage.resize(OBS_Crustal::nz);
    for(unsigned int k = 0; k < OBS_Crustal::nz; ++k) {
      double sum = 0;
      for(unsigned int i = 0; i < OBS_Crustal::nx; ++i) {
        for(unsigned int j = 0; j < OBS_Crustal::ny; ++j) {
          sum += _data[i][j][k];
        }
      }
      _zAverage[k] = sum / (OBS_Crustal::nx * OBS_Crustal::ny);
      //msg::print << "Average velocity at z = " << zs[k] << " is " << _zAverage[k] << msg::endl;
    }
    _cumultiveSlowness.resize(OBS_Crustal::nz);
    _cumultiveSlowness[0] = 0;
    for(unsigned k = 1; k < OBS_Crustal::nz; ++k) {
      _cumultiveSlowness[k] = _cumultiveSlowness[k - 1] + 1 / pow(_zAverage[k], 3);
      msg::print << "Cumultive slowness at z = " << zs[k] << " is " << _cumultiveSlowness[k] << msg::endl;
    }

    // Cut point
    auto cut = std::find_if(_cumultiveSlowness.begin(), _cumultiveSlowness.end(), [this](double x) { return x > 0.5 * this->_cumultiveSlowness.back(); });
    msg::print << "Cut point is at z = " << zs[std::distance(_cumultiveSlowness.begin(), cut)] << "where it is " << *cut << msg::endl;
  }

  void OBS_Crustal::setFrequencyAndG(double frequency, double G)
  {
    auto &instance = OBS_Crustal::instance();
    instance.frequency = frequency;
    instance.G = G;
  }

  double OBS_Crustal::callback(int dim, int tag, double x, double y, double z, double lc)
  {
    // Relies on origin being 0,0,0
    size_t i = static_cast< size_t >(x / h);
    size_t j = static_cast< size_t >(y / h);
    size_t k = static_cast< size_t >(z / h);

    i = std::min(i, nx - 2);
    j = std::min(j, ny - 2);
    k = std::min(k, nz - 2);


    auto &instance = OBS_Crustal::instance();
    //msg::print << "i, j, k " << i << ',' << j << ',' << k << msg::endl;

    double t[3] = {(x - i * h) / h, (y - j * h) / h, (z - k * h) / h};
    double values[2][2][2];
    values[0][0][0] = instance._data.at(i).at(j).at(k);
    values[1][0][0] = instance._data.at(i + 1).at(j).at(k);
    values[0][1][0] = instance._data.at(i).at(j + 1).at(k);
    values[1][1][0] = instance._data.at(i + 1).at(j + 1).at(k);
    values[0][0][1] = instance._data.at(i).at(j).at(k + 1);
    values[1][0][1] = instance._data.at(i + 1).at(j).at(k + 1);
    values[0][1][1] = instance._data.at(i).at(j + 1).at(k + 1);
    values[1][1][1] = instance._data.at(i + 1).at(j + 1).at(k + 1);

    double velocity = values[0][0][0] * (1 - t[0]) * (1 - t[1]) * (1 - t[2]) +
                      values[1][0][0] * t[0] * (1 - t[1]) * (1 - t[2]) +
                      values[0][1][0] * (1 - t[0]) * t[1] * (1 - t[2]) +
                      values[1][1][0] * t[0] * t[1] * (1 - t[2]) +
                      values[0][0][1] * (1 - t[0]) * (1 - t[1]) * t[2] +
                      values[1][0][1] * t[0] * (1 - t[1]) * t[2] +
                      values[0][1][1] * (1 - t[0]) * t[1] * t[2] +
                      values[1][1][1] * t[0] * t[1] * t[2];

    double lambda = velocity / instance.frequency; // Reference freq
    return lambda / instance.G; // 5 points per wavelength
  }
} // namespace example
