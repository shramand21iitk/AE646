##*******************************************************************
#  Copyright (c) 1994-2022 Altair Engineering, Inc.
#  All rights reserved.
#  This source code is confidential and may not be disclosed.
##*******************************************************************

#====================================================================
#
# "vtkToAscii.py:"
#
# "Original:" Ravi Lanka ( Nov 28, 2023 )
#====================================================================

#====================================================================
# Import Modules
#====================================================================
import sys
import os
import re

import  os
import  sys
import  numpy   as np

#====================================================================
# Set Inputs
#====================================================================

def setEnv( rootDir = "" ):

    if not os.path.exists( rootDir ):
        rootDir = os.environ.get("ALTAIR_HOME",None)
        rootDir = str( rootDir ).replace('"','')
        rootDir = os.path.normpath( rootDir )
    if rootDir == None or not os.path.exists( rootDir ):
        raise Exception( "Please set ALTAIR_HOME to the installation location !!" )
    plat    = 'win64'
    if sys.platform == "win32":
        if os.environ.get("HW_DEBUG","0") == "0":
            plat    = 'win64'
        else:
            plat    = 'win64d'
    else:
        plat    = 'linux64'

    pdir    = os.path.join( rootDir, 'common', 'python', 'python3.8', plat, 'bin' )
    hwdir   = os.path.join( rootDir, 'hw', 'bin', plat )
    hpldir  = os.path.join( hwdir, "hpl" )
    if plat in [ 'win64', 'win64d' ]:
        os.add_dll_directory( hwdir )

    sys.path.append(    hwdir       )
    sys.path.append(    hpldir      )
    sys.path.append(    os.path.join( hpldir, 'vtkmodules' )    )
    sys.path.append(    os.path.join( hpldir, 'pvmodules' )     )


#====================================================================
#
# call HwVtkData
#
#====================================================================
class HwVtkData( object ):

    def __init__( self ):

        self.data       = None

    def readData( self, inputFile ):
        ''' read data from input file '''

        if not os.path.exists( inputFile ):
            print( "Input file not found" )
            return None
        print( "Opening data file..." )
        import  paraview.simple         as  psimple
        reader      = psimple.OpenDataFile( inputFile )
        self.data   = psimple.servermanager.Fetch( reader )

        print( "Number of points: ", self.data.GetNumberOfPoints() )
        print( "Number of cells : ", self.data.GetNumberOfCells() )

    def writePointData( self, outputFile, variable ):
        ''' write point data to an output file '''

        import  paraview.numpy_support  as  vns
        if not self.data:
            raise Exception( "No data is read" )

        points  = vns.vtk_to_numpy( self.data.GetPoints().GetData() )
        output  = self.data.GetPointData()
        nArrays = output.GetNumberOfArrays()
        found   = False
        for i in range( nArrays ):
            array   = output.GetArray( i )
            if array.GetName() != variable: continue
            found   = True
            pdata   = vns.vtk_to_numpy( array )
            if array.GetNumberOfComponents() == 1:
                nItems  = len(pdata)
                pdata   = pdata.reshape( (nItems, 1) )
            outdata = np.hstack( ( points, pdata ) )
            print( "Saving to file <%s> " % outputFile )
            np.savetxt( outputFile, outdata, delimiter="," )
            print( "Done." )
        if not found:
            print( "Variable <%s> not found" % variable )

if __name__ == '__main__':
    try:
        if len( sys.argv ) != 4:
            msg = "Usage: %s inputFile outputFile variable" % sys.argv[0]
            raise Exception( msg )
        inputFile   = sys.argv[1]
        outputFile  = sys.argv[2]
        variable    = sys.argv[3]
        setEnv()
        dataObject  = HwVtkData( )
        dataObject.readData( inputFile )
        dataObject.writePointData( outputFile, variable )
    except Exception as err:
        print( str(err) )
