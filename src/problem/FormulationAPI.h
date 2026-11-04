#ifndef DEF_PROBLEM_FORMULATIONAPI_H
#define DEF_PROBLEM_FORMULATIONAPI_H

#include "Formulation.h"
#include <map>

namespace gmshddm {
    namespace problem {

        template <typename T_Scalar>
        class FormulationMultiFieldPetsc {
            private:
                size_t _numRHS;
                std::map<unsigned, Mat> _data;
                // Default constructor is private:
                FormulationMultiFieldPetsc() {}
                void clear();
            public:
                ~FormulationMultiFieldPetsc();
                FormulationMultiFieldPetsc(const FormulationMultiFieldPetsc &other) = delete;
                FormulationMultiFieldPetsc& operator=(const FormulationMultiFieldPetsc &other) = delete;
                FormulationMultiFieldPetsc(FormulationMultiFieldPetsc&& other);
                FormulationMultiFieldPetsc& operator=(FormulationMultiFieldPetsc&& other);
                FormulationMultiFieldPetsc(Formulation<T_Scalar> &formulation, size_t numRHS);
                Mat getData(unsigned idom) const {
                    return this->_data.at(idom);
                }
                size_t numRHS() const {
                    return this->_numRHS;
                }
                FormulationMultiFieldPetsc<T_Scalar> clone() const;

        };
    }
}

#endif