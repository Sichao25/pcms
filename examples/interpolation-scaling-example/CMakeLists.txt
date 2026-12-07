add_executable(interpolation_scaling interpolation_scaling.cpp)
target_link_libraries(interpolation_scaling PRIVATE pcms::field pcms::transfer
                                                    Omega_h::omega_h)
