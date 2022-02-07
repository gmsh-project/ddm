// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include <cstdio>

#if defined(_WIN32) && !defined(__CYGWIN__)
#include <windows.h>
#include <psapi.h>
#endif

#if !defined(WIN32) || defined(__CYGWIN__)
#include <sys/resource.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#if defined(__APPLE__) && defined(__MACH__)
#include <mach/mach.h>
#endif

namespace gmshddm
{


  namespace common
  {

    void GetResources(double &cpuTime, double &peakRSS, double &currentRSS)
    {
      cpuTime = peakRSS = currentRSS = 0.;
#if defined(WIN32) && !defined(__CYGWIN__)
      FILETIME creation, exit, kernel, user;
      if(GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user)) {
        cpuTime = 1.e-7 * 4294967296. * (double)user.dwHighDateTime +
                  1.e-7 * (double)user.dwLowDateTime;
      }
      PROCESS_MEMORY_COUNTERS info;
      GetProcessMemoryInfo(GetCurrentProcess(), &info, sizeof(info));
      peakRSS = info.PeakWorkingSetSize / 1024. / 1024.;
      currentRSS = info.WorkingSetSize / 1024. / 1024.;
#else
      struct rusage r;
      getrusage(RUSAGE_SELF, &r);
      cpuTime = (double)r.ru_utime.tv_sec + 1.e-6 * (double)r.ru_utime.tv_usec;
#if defined(__APPLE__)
      peakRSS = r.ru_maxrss / 1024. / 1024.;
      struct mach_task_basic_info info;
      mach_msg_type_number_t infoCount = MACH_TASK_BASIC_INFO_COUNT;
      if(task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &infoCount) == KERN_SUCCESS)
        currentRSS = info.resident_size / 1024. / 1024.;
#else
      peakRSS = r.ru_maxrss / 1024.;
#if defined(__linux__) || defined(__linux) || defined(linux) || defined(__gnu_linux__)
      FILE *fp = fopen("/proc/self/statm", "r");
      long rss = 0L;
      if(fp) {
        if(fscanf(fp, "%*s%ld", &rss) != 1) rss = 0L;
        fclose(fp);
      }
      currentRSS = (rss * sysconf(_SC_PAGESIZE)) / 1024. / 1024.;
#endif
#endif
#endif
    }


  } // namespace common


} // namespace gmshddm
