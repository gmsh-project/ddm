#include "Options.h"

namespace gmshddm
{


  namespace common
  {


    // protected
    Options::Options()
    {
      _setDefault();
    }

    // protected
    Options::~Options()
    {
    }

    // protected
    void Options::_setDefault()
    {
      memory = false;
      processAffinity = problem::ProcessAffinity::ABCABC;
    }

    Options *Options::_instance = nullptr;

    Options *Options::instance()
    {
      if(_instance == nullptr) _instance = new Options();

      return _instance;
    }

    void Options::destroy()
    {
      if(_instance != nullptr) {
        delete _instance;
        _instance = nullptr;
      }
    }


  } // namespace common


} // namespace gmshddm
